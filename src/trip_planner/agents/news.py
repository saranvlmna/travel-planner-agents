"""News agent: recent news, alerts and events that could affect the trip."""

from trip_planner.agents import research
from trip_planner.agents.nodes_util import revision_context, soft_fail
from trip_planner.prompts import forecast_table, today, trip_context
from trip_planner.schemas import NewsReport
from trip_planner.state import TripState, dump
from trip_planner.tools.langchain_tools import NEWS_TOOLS

SYSTEM = """You are the news and alerts analyst on a trip-planning team. You find recent, real developments at a
destination that a traveller must know about. Today's date is {today}. Only report items published in roughly the
last 30 days, or scheduled for the trip window. Never invent incidents; if nothing notable is happening, say so."""

TASK = """Today's date: {today}
{trip}

Location coordinates: {location}
{forecast}

Find and assess:
- Weather alerts and warnings, natural hazards (floods, landslides, cyclones, wildfires, heatwaves).
- Safety and security issues, protests or strikes (e.g. hartals/bandhs), political unrest.
- Transport disruptions: road or rail closures, flight issues, ferry suspensions.
- Health advisories and outbreaks; closures of major attractions.
- Festivals and events during the trip window that are worth attending or that cause crowds.
For each item give the date, a source URL, severity, and what it means for this trip.
Also give a short weather outlook for the trip (use the forecast if available, otherwise the season).
Set overall_status: all_clear, caution, or reconsider.{revision}"""


@soft_fail("news")
def news_node(state: TripState) -> dict:
    loc = state.get("location") or {}
    location = f"{loc['latitude']}, {loc['longitude']}" if loc.get("latitude") is not None else "unknown"
    task = TASK.format(
        today=today(),
        trip=trip_context(state["trip"]),
        location=location,
        forecast=forecast_table(state.get("forecast") or []),
        revision=revision_context(state, "news"),
    )
    report = research.research_and_extract("news", NewsReport, SYSTEM.format(today=today()), task, NEWS_TOOLS)
    return {"news": dump(report)}
