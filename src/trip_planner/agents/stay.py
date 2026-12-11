"""Stay agent: where to stay and example options that fit the budget and itinerary."""

from trip_planner.agents import research
from trip_planner.agents.nodes_util import revision_context, soft_fail
from trip_planner.prompts import today, trip_context
from trip_planner.schemas import StayReport
from trip_planner.state import TripState, dump
from trip_planner.tools.langchain_tools import STAY_TOOLS

SYSTEM = """You are the accommodation specialist on a trip-planning team. Recommend areas to stay and concrete,
currently operating places that fit the budget level and the itinerary. Today's date is {today}."""

TASK = """{trip}

Areas the itinerary covers, by day:
{areas}

Exchange rate (local → traveller's currency): {exchange}

Recommend 2-3 areas to base in (and whether to split the stay), then 4-6 specific stay options across them with a
typical nightly price in the traveller's currency, why each fits, and booking tips (how far ahead, peak dates).
Include the URLs of your sources.{revision}"""


@soft_fail("stay")
def stay_node(state: TripState) -> dict:
    days = (state.get("itinerary") or {}).get("days") or []
    areas = "\n".join(f"Day {d.get('day_number')}: {d.get('area_focus') or d.get('title', '')}" for d in days)
    task = TASK.format(
        trip=trip_context(state["trip"]),
        areas=areas or "no itinerary available",
        exchange=state.get("exchange") or "not available",
        revision=revision_context(state, "stay"),
    )
    report = research.research_and_extract("stay", StayReport, SYSTEM.format(today=today()), task, STAY_TOOLS)
    return {"stay": dump(report)}
