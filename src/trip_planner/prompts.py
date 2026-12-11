"""Prompt pieces shared by several agents."""

import json
from datetime import date


def today() -> str:
    return date.today().isoformat()


def trip_context(trip: dict) -> str:
    """Readable summary of the structured trip details."""
    if not trip:
        return "Trip details: unknown."
    dates = (
        f"{trip.get('start_date')} to {trip.get('end_date')}"
        if trip.get("start_date")
        else (trip.get("travel_month") or "not fixed yet")
    )
    lines = [
        f"Destination: {trip.get('destination')}, {trip.get('country')}",
        f"Dates: {dates} ({trip.get('duration_days')} days)",
        f"Travellers: {trip.get('travellers')} ({trip.get('traveller_profile') or 'not specified'})",
        f"Starting from: {trip.get('origin') or 'unknown'}",
        f"Nationality: {trip.get('nationality') or 'unknown'}",
        f"Budget: {trip.get('budget_level')}"
        + (f", about {trip.get('budget_amount'):,.0f} {trip.get('currency')} in total" if trip.get("budget_amount") else "")
        + f" (currency for all prices: {trip.get('currency')})",
        f"Interests: {', '.join(trip.get('interests') or []) or 'general sightseeing'}",
        f"Pace: {trip.get('pace')}",
    ]
    if trip.get("special_requirements"):
        lines.append(f"Special requirements: {trip['special_requirements']}")
    return "\n".join(lines)


def revision_block(feedback: list[str], previous: dict | None) -> str:
    """Instructions for applying user change requests; empty when there are none."""
    if not feedback:
        return ""
    requests = "\n".join(f"- {item}" for item in feedback)
    block = (
        "\n\nThe user reviewed an earlier draft and asked for these changes "
        f"(apply all of them, latest last):\n{requests}\n"
    )
    if previous:
        block += (
            "\nPrevious version of your output (keep what the changes don't touch):\n"
            f"{json.dumps(previous, ensure_ascii=False)}\n"
        )
    return block


def climate_table(rows: list[dict]) -> str:
    if not rows:
        return "Climate history: not available."
    lines = ["Monthly climate (average of the last two years): month | high °C | low °C | rain mm | rainy days"]
    lines += [f"{r['month']} | {r['avg_high_c']} | {r['avg_low_c']} | {r['rain_mm']} | {r['rainy_days']}" for r in rows]
    return "\n".join(lines)


def forecast_table(rows: list[dict]) -> str:
    if not rows:
        return "Daily forecast: not available (the trip is more than 16 days away, or dates are not fixed)."
    lines = ["Daily forecast: date | conditions | high °C | low °C | rain chance % | rain mm | wind km/h"]
    lines += [
        f"{r['date']} | {r['summary']} | {r['high_c']} | {r['low_c']} | {r['rain_chance_pct']} | {r['rain_mm']} | {r['wind_kmh']}"
        for r in rows
    ]
    return "\n".join(lines)


def section(title: str, data) -> str:
    """A labelled JSON block of another agent's output for use in a prompt."""
    if not data:
        return f"{title}: not available."
    return f"{title}:\n{json.dumps(data, ensure_ascii=False)}"
