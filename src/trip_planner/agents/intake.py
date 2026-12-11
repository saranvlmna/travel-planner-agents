"""Intake agent: free-text trip description → structured TripRequest, asking the user when needed."""

from datetime import date
from typing import Literal

from langgraph.types import interrupt

from trip_planner import config, llm
from trip_planner.prompts import today
from trip_planner.schemas import TripRequest
from trip_planner.state import TripState, dump

SYSTEM = """You are the intake agent of a trip-planning service. Turn the user's description into structured trip details.

Today's date is {today}. Rules:
- Resolve relative dates ("next March", "this weekend") to ISO dates using today's date. Trips are in the future.
- If both start and end dates are known, duration_days is the inclusive day count.
- If only a month or season is given, set travel_month and leave the dates empty.
- Use the country's standard English name. Default travellers to 1, budget_level to "mid-range", pace to "moderate".
- currency: the user's own currency if stated or clearly implied (e.g. they quote prices in it); otherwise USD.
- missing_info: ask short, friendly questions ONLY for what blocks planning: the destination, or the trip length
  when there are neither dates nor a duration. Everything else has sensible defaults - do not ask about it.
- The user's later answers to your questions override the original description."""


def intake_node(state: TripState) -> dict:
    prompt = f"Trip description:\n{state.get('user_request', '')}"
    answers = state.get("clarifications") or []
    if answers:
        prompt += "\n\nAnswers to follow-up questions:\n" + "\n".join(f"- {a}" for a in answers)
    trip = llm.structured(TripRequest, SYSTEM.format(today=today()), prompt, effort="low")

    if trip.start_date and trip.end_date and not trip.duration_days:
        try:
            span = date.fromisoformat(trip.end_date) - date.fromisoformat(trip.start_date)
            trip.duration_days = span.days + 1
        except ValueError:
            pass
    if not trip.missing_info and trip.duration_days <= 0:
        trip.duration_days = config.DEFAULT_DURATION_DAYS
    if state.get("clarify_rounds", 0) >= config.MAX_CLARIFY_ROUNDS:
        if not trip.destination.strip():
            raise llm.TripPlannerError("No destination given, so there is nothing to plan. Please start again with a place.")
        trip.missing_info = []
        if trip.duration_days <= 0:
            trip.duration_days = config.DEFAULT_DURATION_DAYS
    return {"trip": dump(trip)}


def route_after_intake(state: TripState) -> Literal["clarify", "facts"]:
    missing = (state.get("trip") or {}).get("missing_info") or []
    if missing and state.get("clarify_rounds", 0) < config.MAX_CLARIFY_ROUNDS:
        return "clarify"
    return "facts"


def clarify_node(state: TripState) -> dict:
    questions = state["trip"]["missing_info"]
    answer = interrupt({"type": "clarify", "questions": questions})
    return {
        "clarifications": [*(state.get("clarifications") or []), str(answer)],
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
    }
