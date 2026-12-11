"""Packing agent: packing list from weather, activities and requirements."""

from trip_planner import llm
from trip_planner.agents.nodes_util import revision_context, soft_fail
from trip_planner.prompts import climate_table, forecast_table, trip_context
from trip_planner.schemas import PackingList
from trip_planner.state import TripState, dump

SYSTEM = """You are the packing advisor on a trip-planning team. Write a practical packing list grouped into
categories (clothing, footwear, gear for planned activities, health, documents, electronics, etc.), tailored to the
expected weather, the planned activities, local customs (e.g. modest dress for temples) and any special
requirements. Skip generic filler; every item should have a reason to be on this list."""

TASK = """{trip}

{climate}
{forecast}

Planned activities:
{activities}

Power plugs: {plugs}{revision}"""


@soft_fail("packing")
def packing_node(state: TripState) -> dict:
    days = (state.get("itinerary") or {}).get("days") or []
    activities = "\n".join(
        f"Day {d.get('day_number')}: " + "; ".join(a.get("title", "") for a in d.get("activities") or []) for d in days
    )
    task = TASK.format(
        trip=trip_context(state["trip"]),
        climate=climate_table(state.get("climate") or []),
        forecast=forecast_table(state.get("forecast") or []),
        activities=activities or "not available",
        plugs=(state.get("logistics") or {}).get("power_plugs") or "unknown",
        revision=revision_context(state, "packing"),
    )
    return {"packing": dump(llm.structured(PackingList, SYSTEM, task, effort="low"))}
