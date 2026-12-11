from pathlib import Path

from langgraph.types import Command

from tests.fakes import sample_trip
from trip_planner.graph import build_graph
from trip_planner.schemas import RevisionPlan

SECTIONS = ("destination", "news", "logistics", "itinerary", "stay", "packing", "budget", "document")


def _cfg(thread, auto=False):
    return {"configurable": {"thread_id": thread, "auto_approve": auto}}


def test_graph_happy_path(offline):
    out = build_graph().invoke({"user_request": "5 days in Munnar"}, _cfg("g1", auto=True))
    assert Path(out["pdf_path"]).exists()
    for key in SECTIONS:
        assert out[key], key
    assert offline.runs["Itinerary"] == 1
    assert out["errors"] == []


def test_graph_clarify_then_continue(offline):
    offline.trips = [sample_trip(duration_days=0, missing_info=["How many days?"]), sample_trip()]
    graph, cfg = build_graph(), _cfg("g2")
    first = graph.invoke({"user_request": "Munnar"}, cfg)
    assert first["__interrupt__"][0].value["type"] == "clarify"
    second = graph.invoke(Command(resume="5 days"), cfg)
    assert second["__interrupt__"][0].value["type"] == "review"
    assert second["clarifications"] == ["5 days"]


def test_graph_revision_reruns_from_itinerary(offline):
    graph, cfg = build_graph(), _cfg("g3")
    assert graph.invoke({"user_request": "5 days in Munnar"}, cfg)["__interrupt__"][0].value["type"] == "review"
    again = graph.invoke(Command(resume={"feedback": "make day 3 a beach day"}), cfg)
    assert again["__interrupt__"][0].value["type"] == "review"
    out = graph.invoke(Command(resume={"approved": True}), cfg)
    assert Path(out["pdf_path"]).exists()
    assert offline.runs["Itinerary"] == 2
    assert offline.runs["stay"] == 2
    assert offline.runs["PackingList"] == 2
    assert offline.runs["BudgetReport"] == 2
    assert offline.runs["destination"] == 1
    assert offline.runs["news"] == 1
    assert out["feedback"] == ["make day 3 a beach day"]


def test_graph_revision_of_one_research_agent(offline):
    offline.revision = RevisionPlan(agents=["news", "budget"], instructions="recheck strikes")
    graph, cfg = build_graph(), _cfg("g4")
    graph.invoke({"user_request": "5 days in Munnar"}, cfg)
    graph.invoke(Command(resume={"feedback": "any strikes?"}), cfg)
    graph.invoke(Command(resume={"approved": True}), cfg)
    assert offline.runs["news"] == 2
    assert offline.runs["destination"] == 1 and offline.runs["logistics"] == 1
    assert offline.runs["Itinerary"] == 2


def test_graph_survives_failed_news_agent(offline):
    offline.failing = {"news"}
    out = build_graph().invoke({"user_request": "5 days in Munnar"}, _cfg("g5", auto=True))
    assert Path(out["pdf_path"]).exists()
    assert out["news"] == {}
    assert any(e.startswith("news:") for e in out["errors"])


def test_graph_revision_of_trip_basics_reruns_everything(offline):
    offline.trips = [sample_trip(duration_days=5), sample_trip(duration_days=6)]
    offline.revision = RevisionPlan(agents=["trip"], instructions="6 days now")
    graph, cfg = build_graph(), _cfg("g6")
    graph.invoke({"user_request": "5 days in Munnar"}, cfg)
    graph.invoke(Command(resume={"feedback": "make it 6 days"}), cfg)
    out = graph.invoke(Command(resume={"approved": True}), cfg)
    assert out["trip"]["duration_days"] == 6
    assert offline.runs["TripRequest"] == 2
    assert offline.runs["destination"] == 2 and offline.runs["Itinerary"] >= 2
