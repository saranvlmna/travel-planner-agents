from datetime import date, timedelta

import anthropic
import httpx
import pytest

from tests.fakes import sample_trip
from trip_planner.agents import facts
from trip_planner.agents.nodes_util import revision_context, soft_fail
from trip_planner.tools import country, currency, geo, weather

LOCATION = {"name": "Munnar", "latitude": 10.0, "longitude": 77.0, "country": "India",
            "country_code": "IN", "admin1": "Kerala", "timezone": "Asia/Kolkata"}


@pytest.fixture
def tools(monkeypatch):
    calls = {"forecast": []}
    monkeypatch.setattr(geo, "geocode", lambda place, country="": LOCATION)
    monkeypatch.setattr(weather, "climate_by_month", lambda lat, lon, today: [{"month": "Jan"}] * 12)

    def fake_forecast(lat, lon, start, end):
        calls["forecast"].append((start, end))
        return [{"date": start.isoformat(), "summary": "Clear"}]

    monkeypatch.setattr(weather, "forecast", fake_forecast)
    monkeypatch.setattr(country, "country_info", lambda c: {"name": "India", "code": "IN",
                                                            "currencies": [{"code": "INR"}], "languages": []})
    monkeypatch.setattr(currency, "exchange_rate", lambda b, t: {"base": b, "target": t, "rate": 0.012})
    return calls


def test_facts_without_location(tools, monkeypatch):
    monkeypatch.setattr(geo, "geocode", lambda place, country="": {"error": "Location not found: Munnar"})
    out = facts.facts_node({"trip": sample_trip(currency="USD")})
    assert out["location"] == {}
    assert out["climate"] == []
    assert out["forecast"] == []
    assert out["country"]["code"] == "IN"
    assert out["exchange"]["rate"] == 0.012
    assert len(out["errors"]) == 1 and "Location not found" in out["errors"][0]


def test_facts_skips_forecast_outside_window(tools):
    start = date.today() + timedelta(days=40)
    out = facts.facts_node({"trip": sample_trip(start_date=start.isoformat(),
                                                end_date=(start + timedelta(days=4)).isoformat())})
    assert tools["forecast"] == []
    assert out["forecast"] == []
    assert len(out["climate"]) == 12


def test_facts_fetches_forecast_inside_window(tools):
    start, end = date.today() + timedelta(days=3), date.today() + timedelta(days=20)
    facts.facts_node({"trip": sample_trip(start_date=start.isoformat(), end_date=end.isoformat())})
    assert tools["forecast"] == [(start, date.today() + timedelta(days=16))]


def test_facts_same_currency_exchange(tools):
    out = facts.facts_node({"trip": sample_trip(currency="INR")})
    assert out["exchange"]["base"] == "INR" and out["exchange"]["target"] == "INR"


def test_soft_fail_records_error():
    @soft_fail("news")
    def boom(state):
        raise RuntimeError("boom")

    assert boom({}) == {"news": {}, "errors": ["news: boom"]}


def test_soft_fail_reraises_auth_errors():
    response = httpx.Response(401, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))

    @soft_fail("news")
    def denied(state):
        raise anthropic.AuthenticationError("bad key", response=response, body=None)

    with pytest.raises(anthropic.AuthenticationError):
        denied({})


def test_revision_context_uses_feedback_and_instructions():
    state = {"feedback": ["more food"], "destination": {"overview": "x"},
             "revision": {"agents": ["destination"], "instructions": "Add 3 street-food spots"}}
    text = revision_context(state, "destination")
    assert "more food" in text and "Previous version" in text and "Add 3 street-food spots" in text
    assert revision_context({}, "destination") == ""
