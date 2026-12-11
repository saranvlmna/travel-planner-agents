"""Human review before the PDF, and routing of requested changes to the affected agents."""

from typing import Literal

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from trip_planner import llm
from trip_planner.prompts import trip_context
from trip_planner.schemas import RevisionPlan
from trip_planner.state import TripState, dump

# Order in which agents run; a revision restarts at the earliest stage it touches.
STAGES: list[set[str]] = [
    {"trip"},  # re-runs intake (then everything after it)
    {"destination", "news", "logistics"},
    {"itinerary"},
    {"stay", "packing"},
    {"budget"},
    {"pdf"},
]
# Graph nodes a revision can jump to ("trip" is handled by the intake node).
REVISION_TARGETS = sorted(set().union(*STAGES) - {"trip"}) + ["intake"]

REVISE_SYSTEM = """You coordinate a trip-planning team. The user reviewed a draft plan and asked for changes.
Choose which agents must redo their work to apply the LATEST request; later stages re-run automatically.
- trip: the trip basics - destination, dates, length, number of travellers, budget, interests, pace
  (choose this whenever the request changes any of them; everything is then re-planned)
- destination: best time to visit, places, hidden gems, food, experiences
- news: recent news, alerts, events
- logistics: getting there/around, visa, advisories, money, connectivity
- itinerary: the day-by-day plan (most change requests about days, pace, activities land here)
- stay: where to stay and stay options
- packing: packing list
- budget: cost estimate
- pdf: only wording/presentation of the final document
Pick the fewest agents that can make the change, and write concrete instructions for them."""


def review_summary(state: TripState) -> dict:
    trip = state.get("trip") or {}
    news = state.get("news") or {}
    budget = state.get("budget") or {}
    dates = f"{trip.get('start_date')} to {trip.get('end_date')}" if trip.get("start_date") else trip.get("travel_month", "")
    return {
        "destination": ", ".join(p for p in (trip.get("destination"), trip.get("country")) if p),
        "dates": dates,
        "days": [(d.get("day_number"), d.get("title", "")) for d in (state.get("itinerary") or {}).get("days") or []],
        "news_status": news.get("overall_status", "not available"),
        "alert_count": len(news.get("alerts") or []),
        "budget_range": (
            f"{budget['total_low']:,.0f} - {budget['total_high']:,.0f} {budget.get('currency', '')}".strip()
            if budget else "not available"
        ),
        "stay_areas": [a.get("area", "") for a in (state.get("stay") or {}).get("recommended_areas") or []],
        "errors": list(state.get("errors") or []),
    }


def review_node(state: TripState, config: RunnableConfig) -> dict:
    if (config.get("configurable") or {}).get("auto_approve"):
        return {"approved": True}
    answer = interrupt({"type": "review", "summary": review_summary(state)})
    feedback = (answer or {}).get("feedback", "").strip() if isinstance(answer, dict) else str(answer).strip()
    if not feedback:
        return {"approved": True}
    return {"approved": False, "feedback": [feedback]}


def route_after_review(state: TripState) -> Literal["pdf", "revise"]:
    return "pdf" if state.get("approved") else "revise"


def revise_node(state: TripState) -> dict:
    feedback = state.get("feedback") or []
    earlier = "\n".join(f"- {f}" for f in feedback[:-1]) or "none"
    prompt = (
        f"{trip_context(state.get('trip') or {})}\n\nEarlier requests (already applied): \n{earlier}\n\n"
        f"Latest request: {feedback[-1] if feedback else ''}"
    )
    plan = llm.structured(RevisionPlan, REVISE_SYSTEM, prompt, effort="low")
    update: dict = {"revision": dump(plan)}
    if "trip" in plan.agents and feedback:
        # Intake re-reads the request with this change as an answer that overrides the original.
        update["clarifications"] = [*(state.get("clarifications") or []), feedback[-1]]
    return update


def route_revision(state: TripState) -> list[str]:
    chosen = set((state.get("revision") or {}).get("agents") or [])
    if "trip" in chosen:
        return ["intake"]
    for stage in STAGES:
        hit = chosen & stage
        if hit:
            return sorted(hit)
    return ["itinerary"]
