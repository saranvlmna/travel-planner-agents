"""Claude model factory and structured-output helper."""

from typing import Literal, TypeVar

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from trip_planner import config

T = TypeVar("T", bound=BaseModel)
Effort = Literal["low", "medium", "high"]


class TripPlannerError(Exception):
    """A failure to show the user as-is."""


def get_llm(effort: Effort = "medium") -> ChatAnthropic:
    """Claude with adaptive thinking, explicit effort and server-side refusal fallbacks."""
    model = config.model_name()
    extra: dict = {}
    if model in config.FALLBACK_MODELS:
        extra = {"betas": [config.FALLBACK_BETA], "model_kwargs": {"fallbacks": "default"}}
    return ChatAnthropic(
        model=model,
        max_tokens=config.MAX_TOKENS,
        effort=effort,
        max_retries=3,
        timeout=600,
        **extra,
    )


def check_refusal(message: AIMessage) -> None:
    meta = message.response_metadata or {}
    if meta.get("stop_reason") == "refusal":
        details = meta.get("stop_details") or {}
        category = details.get("category") if isinstance(details, dict) else None
        suffix = f" (category: {category})" if category else ""
        raise TripPlannerError(f"Claude declined this request{suffix}.")


def structured(schema: type[T], system: str, prompt: str, effort: Effort = "low") -> T:
    """One Claude call that returns a validated `schema` instance (native structured outputs)."""
    runnable = get_llm(effort).with_structured_output(schema, method="json_schema", include_raw=True)
    result = runnable.invoke([SystemMessage(system), HumanMessage(prompt)])
    raw = result.get("raw")
    if isinstance(raw, AIMessage):
        check_refusal(raw)
    parsed = result.get("parsed")
    stop_reason = (raw.response_metadata or {}).get("stop_reason") if isinstance(raw, AIMessage) else None
    if parsed is None and stop_reason == "max_tokens":
        raise TripPlannerError(
            f"Claude's {schema.__name__} answer was too long and got cut off at {config.MAX_TOKENS} tokens. "
            "Try a shorter trip or fewer details."
        )
    if parsed is None:
        raise TripPlannerError(f"Could not read Claude's {schema.__name__} output: {result.get('parsing_error')}")
    return parsed
