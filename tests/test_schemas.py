import operator
import typing

from trip_planner.schemas import NewsReport, PackingList, TripRequest
from trip_planner.state import TripState, dump, load

SAMPLE_TRIP = {
    "destination": "Munnar",
    "country": "India",
    "origin": "Bengaluru",
    "nationality": "Indian",
    "start_date": "2027-03-10",
    "end_date": "2027-03-14",
    "duration_days": 5,
    "travel_month": "March",
    "travellers": 2,
    "traveller_profile": "couple",
    "budget_level": "mid-range",
    "budget_amount": 40000.0,
    "currency": "INR",
    "interests": ["tea estates", "waterfalls"],
    "pace": "relaxed",
    "special_requirements": "",
    "missing_info": [],
}


def test_trip_request_roundtrip():
    trip = TripRequest.model_validate(SAMPLE_TRIP)
    assert dump(trip) == SAMPLE_TRIP


def test_load_returns_none_for_missing_key():
    assert load({}, "news", NewsReport) is None


def test_load_rebuilds_model():
    state = {"packing": {"categories": [{"category": "Clothes", "items": ["Rain jacket"]}], "notes": ""}}
    assert load(state, "packing", PackingList).categories[0].items == ["Rain jacket"]


def test_feedback_reducer_appends():
    hints = typing.get_type_hints(TripState, include_extras=True)
    assert operator.add in hints["feedback"].__metadata__
    assert operator.add in hints["errors"].__metadata__
