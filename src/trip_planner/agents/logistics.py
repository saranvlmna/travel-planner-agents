"""Logistics agent: getting there and around, entry rules, money, connectivity, safety."""

import json

from trip_planner.agents import research
from trip_planner.agents.nodes_util import revision_context, soft_fail
from trip_planner.prompts import today, trip_context
from trip_planner.schemas import LogisticsReport
from trip_planner.state import TripState, dump
from trip_planner.tools.langchain_tools import LOGISTICS_TOOLS

SYSTEM = """You are the travel logistics specialist on a trip-planning team. Give practical, current guidance and
prefer official sources (government travel advisories, embassy and immigration sites, transport operators).
Today's date is {today}."""

TASK = """{trip}

Country facts: {country}
Traveller nationality: {nationality}

Research and report:
- Getting there from the traveller's starting point (main options, typical journey times, tips).
- Getting around locally (taxis, ride-hailing, buses, trains, hiring a driver, scooters; what works best here).
- Visa and entry requirements for this nationality; if nationality is unknown, give general guidance and say
  where to check.
- The current official travel advisory level/summary.
- Health and safety tips, money and payments (cash vs cards, ATMs, tipping), mobile data/SIM/eSIM,
  power plug types and voltage, emergency phone numbers, useful local phrases.
Include the URLs of your sources.{revision}"""


@soft_fail("logistics")
def logistics_node(state: TripState) -> dict:
    trip = state["trip"]
    task = TASK.format(
        trip=trip_context(trip),
        country=json.dumps(state.get("country") or {}, ensure_ascii=False),
        nationality=trip.get("nationality") or "unknown",
        revision=revision_context(state, "logistics"),
    )
    report = research.research_and_extract(
        "logistics", LogisticsReport, SYSTEM.format(today=today()), task, LOGISTICS_TOOLS
    )
    return {"logistics": dump(report)}
