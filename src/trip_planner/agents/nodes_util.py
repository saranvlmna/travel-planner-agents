"""Helpers shared by graph nodes."""

import functools

import anthropic
from langgraph.errors import GraphInterrupt

from trip_planner.prompts import revision_block
from trip_planner.state import TripState

# Failures that must stop the whole run rather than blank out one section.
FATAL = (anthropic.AuthenticationError, anthropic.PermissionDeniedError, GraphInterrupt)


def soft_fail(key: str):
    """On error, leave this node's section empty and record the error instead of failing the run."""

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(state, *args, **kwargs):
            try:
                return fn(state, *args, **kwargs)
            except FATAL:
                raise
            except Exception as exc:  # noqa: BLE001
                return {key: {}, "errors": [f"{key}: {exc}"]}

        return wrapper

    return decorator


def revision_context(state: TripState, key: str) -> str:
    """User change requests (+ this agent's previous output) to append to its task."""
    text = revision_block(state.get("feedback") or [], state.get(key) or None)
    instructions = (state.get("revision") or {}).get("instructions")
    if text and instructions:
        text += f"\nCoordinator's instructions for this revision: {instructions}\n"
    return text
