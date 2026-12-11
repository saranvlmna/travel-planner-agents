from collections import Counter

import pytest

from tests.fakes import full_state, minimal, sample_trip
from trip_planner import config, llm, schemas
from trip_planner.agents import research
from trip_planner.tools import country, currency, geo, weather


class Offline:
    """Replaces every LLM and network call with canned results and counts agent runs."""

    def __init__(self):
        self.runs = Counter()
        self.trips = []  # queue of TripRequest dicts for intake; last one repeats
        self.revision = schemas.RevisionPlan(agents=["itinerary"], instructions="Change day 3")
        self.failing = set()  # agent names whose research raises
        self.canned = full_state()

    def structured(self, schema, system, prompt, effort="low"):
        name = schema.__name__
        self.runs[name] += 1
        if schema is schemas.TripRequest:
            trip = self.trips.pop(0) if len(self.trips) > 1 else (self.trips[0] if self.trips else sample_trip())
            return schemas.TripRequest(**trip)
        if schema is schemas.RevisionPlan:
            return self.revision
        key = {"Itinerary": "itinerary", "PackingList": "packing", "BudgetReport": "budget",
               "TripDocument": "document"}.get(name)
        if key and key in self.failing:
            raise RuntimeError(f"{key} failed")
        return schema.model_validate(self.canned[key]) if key else minimal(schema)

    def research_and_extract(self, name, schema, system, task, tools):
        self.runs[name] += 1
        if name in self.failing:
            raise RuntimeError(f"{name} failed")
        return schema.model_validate(self.canned[name])


@pytest.fixture
def offline(monkeypatch, tmp_path):
    fake = Offline()
    monkeypatch.setattr(llm, "structured", fake.structured)
    monkeypatch.setattr(research, "research_and_extract", fake.research_and_extract)
    monkeypatch.setattr(geo, "geocode", lambda place, country="": {
        "name": "Munnar", "latitude": 10.0, "longitude": 77.0, "country": "India", "country_code": "IN",
        "admin1": "Kerala", "timezone": "Asia/Kolkata"})
    monkeypatch.setattr(weather, "climate_by_month", lambda lat, lon, today: fake.canned["climate"])
    monkeypatch.setattr(weather, "forecast", lambda lat, lon, s, e: [])
    monkeypatch.setattr(country, "country_info", lambda c: fake.canned["country"])
    monkeypatch.setattr(currency, "exchange_rate", lambda b, t: {"base": b, "target": t, "rate": 1.0})
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    return fake
