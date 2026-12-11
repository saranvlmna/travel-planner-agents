"""Itinerary agent: day-by-day plan from the research results."""

from trip_planner import llm
from trip_planner.agents.nodes_util import revision_context
from trip_planner.prompts import climate_table, forecast_table, section, today, trip_context
from trip_planner.state import TripState, dump
from trip_planner.schemas import Itinerary

SYSTEM = """You are the itinerary planner on a trip-planning team. Build a realistic day-by-day plan.
Today's date is {today}.
- Exactly one DayPlan per trip day, numbered from 1, with dates when the trip dates are known.
- Group places that are in the same area on the same day; allow realistic travel time between them.
- Match the traveller's pace (relaxed: 2-3 things a day with free time; packed: full days) and interests.
- Use the forecast or climate for each day's weather_note; put outdoor/viewpoint activities on clearer days or mornings.
- Day 1 starts with arrival, the last day ends with departure (use the logistics notes on getting there).
- Respect news alerts: avoid affected areas or dates and say why.
- est_cost_per_person in the traveller's currency (use the exchange rate). Suggest meals with local dishes.
- Give rainy-day alternatives."""

TASK = """{trip}

{climate}
{forecast}
Exchange rate: {exchange}

{destination}

{news}

{logistics}

Plan all {days} days.{revision}"""


def _logistics_summary(logistics: dict) -> dict:
    return {k: logistics.get(k) for k in ("getting_there", "getting_around")} if logistics else {}


def _news_summary(news: dict) -> dict:
    if not news:
        return {}
    keep = ("title", "summary", "date", "severity", "impact_on_trip")
    return {
        "overall_status": news.get("overall_status"),
        "weather_outlook": news.get("weather_outlook"),
        "alerts": [{k: a.get(k) for k in keep} for a in news.get("alerts") or []],
        "events_during_trip": [{k: e.get(k) for k in keep} for e in news.get("events_during_trip") or []],
    }


def itinerary_node(state: TripState) -> dict:
    trip = state["trip"]
    days = trip.get("duration_days") or 1
    task = TASK.format(
        trip=trip_context(trip),
        climate=climate_table(state.get("climate") or []),
        forecast=forecast_table(state.get("forecast") or []),
        exchange=state.get("exchange") or "not available",
        destination=section("Destination research", state.get("destination")),
        news=section("News and alerts", _news_summary(state.get("news") or {})),
        logistics=section("Logistics", _logistics_summary(state.get("logistics") or {})),
        days=days,
        revision=revision_context(state, "itinerary"),
    )
    system = SYSTEM.format(today=today())
    plan = llm.structured(Itinerary, system, task, effort="medium")
    if len(plan.days) != days:
        correction = (
            f"\n\nYour previous answer had {len(plan.days)} days, but the trip is {days} days. "
            f"Return exactly {days} DayPlans."
        )
        plan = llm.structured(Itinerary, system, task + correction, effort="medium")
    return {"itinerary": dump(plan)}
