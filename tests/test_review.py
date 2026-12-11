from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from tests.fakes import sample_trip
from trip_planner import llm
from trip_planner.agents import review
from trip_planner.schemas import RevisionPlan
from trip_planner.state import TripState


def _state(agents):
    return {"revision": {"agents": agents, "instructions": ""}}


def test_route_revision_earliest_stage():
    assert review.route_revision(_state(["packing", "news"])) == ["news"]
    assert review.route_revision(_state(["stay", "packing", "budget"])) == ["packing", "stay"]
    assert review.route_revision(_state(["pdf"])) == ["pdf"]
    assert review.route_revision(_state([])) == ["itinerary"]


def _review_graph():
    builder = StateGraph(TripState)
    builder.add_node("review", review.review_node)
    builder.add_edge(START, "review")
    builder.add_edge("review", END)
    return builder.compile(checkpointer=InMemorySaver())


def test_review_interrupt_feedback():
    graph = _review_graph()
    cfg = {"configurable": {"thread_id": "r1"}}
    first = graph.invoke({"trip": sample_trip()}, cfg)
    payload = first["__interrupt__"][0].value
    assert payload["type"] == "review"
    assert payload["summary"]["destination"] == "Munnar, India"
    out = graph.invoke(Command(resume={"feedback": "swap day 3 for a beach day"}), cfg)
    assert out["approved"] is False
    assert out["feedback"] == ["swap day 3 for a beach day"]


def test_review_approve():
    graph = _review_graph()
    cfg = {"configurable": {"thread_id": "r2"}}
    graph.invoke({"trip": sample_trip()}, cfg)
    assert graph.invoke(Command(resume={"approved": True}), cfg)["approved"] is True


def test_review_auto_approve():
    graph = _review_graph()
    out = graph.invoke({"trip": sample_trip()}, {"configurable": {"thread_id": "r3", "auto_approve": True}})
    assert "__interrupt__" not in out
    assert out["approved"] is True


def test_route_after_review():
    assert review.route_after_review({"approved": True}) == "pdf"
    assert review.route_after_review({"approved": False}) == "revise"


def test_revise_node_uses_latest_feedback(monkeypatch):
    prompts = []

    def fake(schema, system, prompt, effort="low"):
        prompts.append(prompt)
        return RevisionPlan(agents=["itinerary"], instructions="Make day 3 a beach day")

    monkeypatch.setattr(llm, "structured", fake)
    out = review.revise_node({"trip": sample_trip(), "feedback": ["old", "swap day 3"]})
    assert out["revision"] == {"agents": ["itinerary"], "instructions": "Make day 3 a beach day"}
    assert "swap day 3" in prompts[0]


def test_review_summary_shape():
    state = {"trip": sample_trip(start_date="2027-03-10", end_date="2027-03-14"),
             "itinerary": {"days": [{"day_number": 1, "title": "Arrival"}]},
             "news": {"overall_status": "caution", "alerts": [{}, {}]},
             "budget": {"total_low": 100, "total_high": 200, "currency": "INR"},
             "stay": {"recommended_areas": [{"area": "Chithirapuram"}]}, "errors": ["news: x"]}
    s = review.review_summary(state)
    assert s["days"] == [(1, "Arrival")]
    assert s["news_status"] == "caution" and s["alert_count"] == 2
    assert s["budget_range"] == "100 - 200 INR"
    assert s["stay_areas"] == ["Chithirapuram"]
    assert s["dates"] == "2027-03-10 to 2027-03-14"


def test_route_revision_trip_basics_restart_at_intake():
    assert review.route_revision(_state(["trip", "itinerary"])) == ["intake"]


def test_revise_node_trip_change_becomes_clarification(monkeypatch):
    monkeypatch.setattr(llm, "structured",
                        lambda *a, **k: RevisionPlan(agents=["trip"], instructions="Trip is now 6 days"))
    out = review.revise_node({"trip": sample_trip(), "clarifications": ["5 days"], "feedback": ["make it 6 days"]})
    assert out["clarifications"] == ["5 days", "make it 6 days"]
    assert out["revision"]["agents"] == ["trip"]
