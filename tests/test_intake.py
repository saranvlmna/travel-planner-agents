from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from tests.fakes import sample_trip
from trip_planner import llm
from trip_planner.agents import intake
from trip_planner.schemas import TripRequest
from trip_planner.state import TripState


def test_route_to_clarify_when_missing():
    state = {"trip": sample_trip(missing_info=["How many days?"]), "clarify_rounds": 0}
    assert intake.route_after_intake(state) == "clarify"
    state["clarify_rounds"] = 2
    assert intake.route_after_intake(state) == "facts"


def test_route_to_facts_when_complete():
    assert intake.route_after_intake({"trip": sample_trip()}) == "facts"


def test_intake_defaults_duration_after_max_rounds(monkeypatch):
    monkeypatch.setattr(llm, "structured", lambda *a, **k: TripRequest(**sample_trip(
        duration_days=0, missing_info=["How long?"])))
    result = intake.intake_node({"user_request": "Munnar trip", "clarifications": ["no idea"], "clarify_rounds": 2})
    assert result["trip"]["duration_days"] == 3
    assert result["trip"]["missing_info"] == []


def test_intake_prompt_includes_request_clarifications_and_today(monkeypatch):
    prompts = []

    def fake(schema, system, prompt, effort="low"):
        prompts.append(system + prompt)
        return TripRequest(**sample_trip())

    monkeypatch.setattr(llm, "structured", fake)
    intake.intake_node({"user_request": "Munnar with my wife", "clarifications": ["5 days"]})
    from trip_planner.prompts import today
    assert "Munnar with my wife" in prompts[0]
    assert "5 days" in prompts[0]
    assert today() in prompts[0]


def test_clarify_appends_answer():
    builder = StateGraph(TripState)
    builder.add_node("clarify", intake.clarify_node)
    builder.add_edge(START, "clarify")
    builder.add_edge("clarify", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "t1"}}
    first = graph.invoke({"trip": sample_trip(missing_info=["How many days?"])}, cfg)
    assert first["__interrupt__"][0].value == {"type": "clarify", "questions": ["How many days?"]}
    out = graph.invoke(Command(resume="5 days"), cfg)
    assert out["clarifications"] == ["5 days"]
    assert out["clarify_rounds"] == 1


def test_intake_without_destination_after_max_rounds_raises(monkeypatch):
    import pytest

    monkeypatch.setattr(llm, "structured", lambda *a, **k: TripRequest(**sample_trip(
        destination="", country="", missing_info=["Where to?"])))
    with pytest.raises(llm.TripPlannerError):
        intake.intake_node({"user_request": "a holiday", "clarify_rounds": 2})


def test_intake_defaults_duration_when_not_asked(monkeypatch):
    monkeypatch.setattr(llm, "structured", lambda *a, **k: TripRequest(**sample_trip(
        start_date="2027-03-10", end_date="", duration_days=0, missing_info=[])))
    result = intake.intake_node({"user_request": "Munnar from March 10"})
    assert result["trip"]["duration_days"] == 3
