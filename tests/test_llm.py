import pytest
from langchain_core.messages import AIMessage, HumanMessage

from trip_planner.llm import TripPlannerError, check_refusal, get_llm
from trip_planner.prompts import revision_block


@pytest.fixture(autouse=True)
def fake_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("TRIP_PLANNER_MODEL", raising=False)


def test_payload_has_effort_and_fallbacks():
    p = get_llm("low")._get_request_payload([HumanMessage("hi")])
    assert p["output_config"]["effort"] == "low"
    assert p["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in p["betas"]
    assert "temperature" not in p
    assert p["model"] == "claude-opus-5-5"


def test_model_env_override(monkeypatch):
    monkeypatch.setenv("TRIP_PLANNER_MODEL", "claude-sonnet-5-5")
    p = get_llm()._get_request_payload([HumanMessage("hi")])
    assert p["model"] == "claude-sonnet-5-5"


def test_check_refusal_raises():
    with pytest.raises(TripPlannerError):
        check_refusal(AIMessage("", response_metadata={"stop_reason": "refusal"}))


def test_check_refusal_passes_normal_message():
    check_refusal(AIMessage("ok", response_metadata={"stop_reason": "end_turn"}))


def test_revision_block_empty_without_feedback():
    assert revision_block([], {"a": 1}) == ""
    block = revision_block(["swap day 3"], {"a": 1})
    assert "swap day 3" in block
    assert "Previous version" in block


def test_structured_raises_clear_error_on_max_tokens(monkeypatch):
    from trip_planner import llm
    from trip_planner.schemas import PackingList

    class FakeRunnable:
        def invoke(self, messages):
            return {"raw": AIMessage("{\"categ", response_metadata={"stop_reason": "max_tokens"}),
                    "parsed": None, "parsing_error": ValueError("bad json")}

    class FakeLLM:
        def with_structured_output(self, *a, **k):
            return FakeRunnable()

    monkeypatch.setattr(llm, "get_llm", lambda effort="low": FakeLLM())
    with pytest.raises(TripPlannerError, match="too long"):
        llm.structured(PackingList, "sys", "prompt")
