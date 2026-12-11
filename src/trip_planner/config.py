"""Settings and constants shared across the app."""

import os
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models that accept the server-side `fallbacks` parameter.
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-fable-5-2", "claude-fable-5-1", "claude-sonnet-5-5"}

MAX_TOKENS = 16000
HTTP_TIMEOUT = 20.0
USER_AGENT = "trip-planner/0.1 (personal travel planning tool)"

FORECAST_WINDOW_DAYS = 16
MAX_CLARIFY_ROUNDS = 2
DEFAULT_DURATION_DAYS = 3
RESEARCH_MAX_TURNS = 12
WEB_SEARCH_MAX_USES = 6
GUIDE_MAX_CHARS = 12000

OUTPUT_DIR = Path("output")


def model_name() -> str:
    """Claude model id, read at call time so `TRIP_PLANNER_MODEL` can override it."""
    return os.getenv("TRIP_PLANNER_MODEL") or DEFAULT_MODEL


def load_env() -> None:
    """Load variables from a local `.env` file without overriding the real environment."""
    load_dotenv(override=False)
