"""Test doubles for chat models."""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel


class ScriptedModel(GenericFakeChatModel):
    """Returns scripted AIMessages in order; bind_tools is a no-op; counts calls."""

    calls: int = 0

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def scripted(*messages) -> ScriptedModel:
    return ScriptedModel(messages=iter(messages))


def sample_trip(**overrides) -> dict:
    trip = {
        "destination": "Munnar", "country": "India", "origin": "Bengaluru", "nationality": "Indian",
        "start_date": "", "end_date": "", "duration_days": 5, "travel_month": "March", "travellers": 2,
        "traveller_profile": "couple", "budget_level": "mid-range", "budget_amount": 0.0, "currency": "INR",
        "interests": ["tea estates", "waterfalls"], "pace": "relaxed", "special_requirements": "",
        "missing_info": [],
    }
    trip.update(overrides)
    return trip


def minimal(schema, **overrides):
    """A valid instance of `schema` with empty/zero values (first option for Literals)."""
    import typing

    from pydantic import BaseModel

    def empty(annotation):
        origin = typing.get_origin(annotation)
        if origin is typing.Literal:
            return typing.get_args(annotation)[0]
        if origin is list:
            return []
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            return minimal(annotation).model_dump()
        return {str: "", int: 0, float: 0.0, bool: False}.get(annotation, None)

    data = {name: empty(field.annotation) for name, field in schema.model_fields.items()}
    data.update(overrides)
    return schema.model_validate(data)
