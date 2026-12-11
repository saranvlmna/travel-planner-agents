"""Destination agent: best time to visit, places, food and local experiences."""

from trip_planner.agents import research
from trip_planner.agents.nodes_util import revision_context, soft_fail
from trip_planner.prompts import climate_table, today, trip_context
from trip_planner.schemas import DestinationReport
from trip_planner.state import TripState, dump
from trip_planner.tools.langchain_tools import DESTINATION_TOOLS

SYSTEM = """You are a destination expert on a trip-planning team. You research a destination so the itinerary planner
can build a great day-by-day plan. Be specific: real place names, what makes each worth visiting, practical tips.
Today's date is {today}."""

TASK = """{trip}

Location: {location}
{climate}

Research and report:
1. Best time to visit: best months, months to avoid and why (monsoon, heat, crowds, festivals). Use the climate table.
2. Assess the traveller's dates or month against that. If they have no dates, recommend when to go.
3. 8-12 top places and things to do that match their interests, each with its area/locality (used to group places
   into days), best time of day, entry fee, suggested hours and tips.
4. 3-5 hidden gems most visitors miss.
5. Local food to try, local experiences, and etiquette/cultural tips.
Include the URLs of your sources.{revision}"""


@soft_fail("destination")
def destination_node(state: TripState) -> dict:
    loc = state.get("location") or {}
    location = f"{loc['latitude']}, {loc['longitude']}" if loc.get("latitude") is not None else "coordinates unknown"
    task = TASK.format(
        trip=trip_context(state["trip"]),
        location=location,
        climate=climate_table(state.get("climate") or []),
        revision=revision_context(state, "destination"),
    )
    report = research.research_and_extract(
        "destination", DestinationReport, SYSTEM.format(today=today()), task, DESTINATION_TOOLS
    )
    return {"destination": dump(report)}
