"""Graph state. Values are plain dicts so the checkpointer serializes them cleanly."""

import operator
from typing import Annotated, TypedDict, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class TripState(TypedDict, total=False):
    user_request: str
    clarifications: list[str]
    clarify_rounds: int
    trip: dict
    location: dict
    climate: list[dict]
    forecast: list[dict]
    country: dict
    exchange: dict
    destination: dict
    news: dict
    logistics: dict
    itinerary: dict
    stay: dict
    packing: dict
    budget: dict
    document: dict
    feedback: Annotated[list[str], operator.add]
    revision: dict
    approved: bool
    pdf_path: str
    errors: Annotated[list[str], operator.add]


def load(state: TripState, key: str, model: type[T]) -> T | None:
    """Rebuild a model from state; None when the key is missing or empty."""
    data = state.get(key)
    if not data:
        return None
    return model.model_validate(data)


def dump(obj: BaseModel) -> dict:
    return obj.model_dump(mode="json")
