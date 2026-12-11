import pytest

from tests.fakes import minimal, sample_trip
from trip_planner.agents import destination, logistics, news, research
from trip_planner.prompts import today


@pytest.fixture
def captured(monkeypatch):
    calls = []

    def fake(name, schema, system, task, tools):
        calls.append({"name": name, "system": system, "task": task, "tools": tools})
        return minimal(schema)

    monkeypatch.setattr(research, "research_and_extract", fake)
    return calls


CLIMATE = [{"month": "Jan", "avg_high_c": 22.3, "avg_low_c": 13.1, "rain_mm": 111.7, "rainy_days": 14.0}]
FORECAST = [{"date": "2026-12-14", "summary": "Thunderstorm", "high_c": 24, "low_c": 14,
             "rain_chance_pct": 90, "rain_mm": 20, "wind_kmh": 30}]


def test_destination_task_includes_climate_and_interests(captured):
    out = destination.destination_node({"trip": sample_trip(), "climate": CLIMATE,
                                        "location": {"latitude": 10.0, "longitude": 77.0}})
    task = captured[0]["task"]
    assert "22.3" in task and "Jan" in task
    assert "tea estates" in task
    assert out["destination"]["overview"] == ""


def test_news_task_includes_today_and_forecast(captured):
    news.news_node({"trip": sample_trip(), "forecast": FORECAST, "location": {}})
    task = captured[0]["task"]
    assert today() in task
    assert "Thunderstorm" in task


def test_logistics_unknown_nationality_note(captured):
    logistics.logistics_node({"trip": sample_trip(nationality=""), "country": {"name": "India"}})
    assert "unknown" in captured[0]["task"].lower()


def test_agent_revision_includes_previous_output(captured):
    destination.destination_node({"trip": sample_trip(), "feedback": ["more food places"],
                                  "destination": {"overview": "old overview"}})
    task = captured[0]["task"]
    assert "more food places" in task
    assert "Previous version" in task and "old overview" in task


def test_research_agent_failure_is_soft(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("search down")

    monkeypatch.setattr(research, "research_and_extract", boom)
    out = news.news_node({"trip": sample_trip()})
    assert out == {"news": {}, "errors": ["news: search down"]}
