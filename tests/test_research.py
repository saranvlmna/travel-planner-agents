from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from tests.fakes import scripted
from trip_planner import llm
from trip_planner.agents import research
from trip_planner.schemas import PackingList


def test_subgraph_runs_tool_then_finishes():
    seen = []

    @tool
    def echo(x: str) -> str:
        """Echo x."""
        seen.append(x)
        return x

    model = scripted(
        AIMessage("", tool_calls=[{"name": "echo", "args": {"x": "hi"}, "id": "1"}]),
        AIMessage("done"),
    )
    graph = research.build_research_subgraph(model, [echo], "test")
    out = graph.invoke({"messages": [("user", "go")]})
    assert seen == ["hi"]
    assert out["messages"][-1].content == "done"


def test_subgraph_continues_on_pause_turn():
    model = scripted(
        AIMessage("partial", response_metadata={"stop_reason": "pause_turn"}),
        AIMessage("final", response_metadata={"stop_reason": "end_turn"}),
    )
    graph = research.build_research_subgraph(model, [], "test")
    out = graph.invoke({"messages": [("user", "go")]})
    assert out["messages"][-1].content == "final"
    assert model.calls == 2


def test_subgraph_emits_progress_events():
    model = scripted(AIMessage(
        [{"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"query": "Munnar weather alerts"}},
         {"type": "text", "text": "notes"}],
        response_metadata={"stop_reason": "end_turn"},
    ))
    graph = research.build_research_subgraph(model, [], "news")
    events = [chunk for mode, chunk in graph.stream({"messages": [("user", "go")]}, stream_mode=["custom", "updates"])
              if mode == "custom"]
    assert events == [{"agent": "news", "event": "web_search", "detail": "Munnar weather alerts"}]


def test_research_and_extract_uses_structured(monkeypatch):
    prompts = []
    monkeypatch.setattr(research, "run_research_agent", lambda *a, **k: "notes about rain")

    def fake_structured(schema, system, prompt, effort="low"):
        prompts.append(prompt)
        return PackingList(categories=[], notes="x")

    monkeypatch.setattr(llm, "structured", fake_structured)
    result = research.research_and_extract("packing", PackingList, "sys", "task", [])
    assert result.notes == "x"
    assert "notes about rain" in prompts[0]


def test_research_marks_truncated_notes(monkeypatch):
    model = scripted(AIMessage("partial notes", response_metadata={"stop_reason": "max_tokens"}))
    monkeypatch.setattr(llm, "get_llm", lambda effort="medium": model)
    notes = research.run_research_agent("news", "sys", "task", [])
    assert notes.startswith("partial notes")
    assert "cut off" in notes
