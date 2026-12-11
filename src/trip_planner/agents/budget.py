"""Budget agent: cost estimate in the traveller's currency. Totals are computed in code."""

from trip_planner import llm
from trip_planner.agents.nodes_util import revision_context, soft_fail
from trip_planner.prompts import section, trip_context
from trip_planner.schemas import BudgetReport
from trip_planner.state import TripState, dump

SYSTEM = """You are the budget analyst on a trip-planning team. Estimate the whole group's trip cost in the
traveller's currency as low-high ranges per category: transport to and from the destination, local transport,
accommodation (all nights), food, activities and entry fees, and a buffer for extras. Base it on the itinerary
costs, the stay options and local price levels for the budget level. Explain the exchange rate used and give
money-saving tips. Do not worry about totals; they are computed separately."""

TASK = """{trip}

Exchange rate: {exchange}

{itinerary}

{stay}

{logistics}{revision}"""


def compute_totals(report: BudgetReport, travellers: int, budget_amount: float = 0.0) -> BudgetReport:
    total_low = round(sum(line.amount_low for line in report.lines), 2)
    total_high = round(sum(line.amount_high for line in report.lines), 2)
    people = max(travellers, 1)
    note = report.fits_budget
    if budget_amount > 0:
        prefix = "Within budget" if total_high <= budget_amount else "Over budget"
        note = (
            f"{prefix}: budget {budget_amount:,.0f} {report.currency} vs estimate "
            f"{total_low:,.0f}-{total_high:,.0f} {report.currency}. {report.fits_budget}"
        ).strip()
    return report.model_copy(update={
        "total_low": total_low,
        "total_high": total_high,
        "per_person_low": round(total_low / people, 2),
        "per_person_high": round(total_high / people, 2),
        "fits_budget": note,
    })


def _itinerary_costs(itinerary: dict) -> list[dict]:
    return [
        {"day": d.get("day_number"),
         "activities": [{"title": a.get("title"), "cost_per_person": a.get("est_cost_per_person")}
                        for a in d.get("activities") or []]}
        for d in itinerary.get("days") or []
    ]


@soft_fail("budget")
def budget_node(state: TripState) -> dict:
    trip = state["trip"]
    stay = state.get("stay") or {}
    task = TASK.format(
        trip=trip_context(trip),
        exchange=state.get("exchange") or "not available",
        itinerary=section("Itinerary activity costs (per person)", _itinerary_costs(state.get("itinerary") or {})),
        stay=section("Stay options", stay.get("options")),
        logistics=section("Getting there", (state.get("logistics") or {}).get("getting_there")),
        revision=revision_context(state, "budget"),
    )
    report = llm.structured(BudgetReport, SYSTEM, task, effort="medium")
    report = report.model_copy(update={"currency": trip.get("currency") or report.currency})
    report = compute_totals(report, trip.get("travellers") or 1, trip.get("budget_amount") or 0.0)
    return {"budget": dump(report)}
