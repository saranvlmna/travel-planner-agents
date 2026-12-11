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


def full_state() -> dict:
    """A state with every section filled, for renderer and graph tests."""
    from trip_planner import schemas as s

    place = minimal(s.Place, name="Eravikulam National Park", category="nature", area="Rajamala",
                    description="Home of the Nilgiri tahr.", why_visit="Rolling grassland views.",
                    best_time_of_day="Morning", entry_fee="₹200", tips="Go early.", suggested_hours=3)
    activity = minimal(s.Activity, time_slot="Morning", title="Eravikulam visit", place_name="Eravikulam",
                       area="Rajamala", description="Shuttle up and walk.", duration_hours=3, est_cost_per_person=200)
    day = lambda n: minimal(s.DayPlan, day_number=n, date=f"2027-03-1{n}", title=f"Day {n} in the hills",
                            area_focus="Rajamala", weather_note="Sunny, 24°C", activities=[activity],
                            meals=["Appam with stew"], travel_notes="30 min drive")
    alert = minimal(s.NewsItem, title="Landslide warning in Idukki", summary="Heavy rain expected.",
                    category="weather", severity="warning", date="2027-03-08",
                    source_url="https://example.com/alert", impact_on_trip="Avoid Gap Road on day 2.")
    budget_line = minimal(s.BudgetLine, category="Stay", description="4 nights", amount_low=12000, amount_high=20000)
    return {
        "user_request": "5 days in Munnar",
        "trip": sample_trip(start_date="2027-03-10", end_date="2027-03-14"),
        "location": {"name": "Munnar", "latitude": 10.09, "longitude": 77.06, "country_code": "IN"},
        "climate": [{"month": m, "avg_high_c": 24.0, "avg_low_c": 14.0, "rain_mm": 50.0, "rainy_days": 5.0}
                    for m in ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]],
        "forecast": [{"date": "2027-03-10", "summary": "Clear", "high_c": 25, "low_c": 14, "rain_chance_pct": 10,
                      "rain_mm": 0, "wind_kmh": 8}],
        "country": {"name": "India", "code": "IN", "currencies": [{"code": "INR"}], "languages": ["Hindi"]},
        "exchange": {"base": "INR", "target": "INR", "rate": 1.0},
        "destination": minimal(s.DestinationReport, overview="Tea country in the Western Ghats.",
                               best_time_summary="September to March.", best_months=["Sep", "Oct"],
                               months_to_avoid=["Jul"], top_places=[place], hidden_gems=[place],
                               food_to_try=["Puttu"], sources=["https://en.wikivoyage.org/wiki/Munnar"]).model_dump(),
        "news": minimal(s.NewsReport, overall_status="caution", status_summary="Some rain alerts.",
                        weather_outlook="Mostly dry.", alerts=[alert], events_during_trip=[],
                        sources=["https://example.com/alert"]).model_dump(),
        "logistics": minimal(s.LogisticsReport, getting_there=["Fly to Kochi, then 4h drive."],
                             visa_and_entry="Not needed for Indian citizens.", power_plugs="Type C/D, 230V",
                             emergency_numbers=["112"]).model_dump(),
        "itinerary": minimal(s.Itinerary, summary="A relaxed hill trip.", days=[day(n) for n in range(1, 6)],
                             rainy_day_alternatives=["Tea museum"]).model_dump(),
        "stay": minimal(s.StayReport, recommended_areas=[minimal(s.StayArea, area="Chithirapuram", why="Quiet")],
                        options=[minimal(s.StayOption, name="Tea Valley Homestay", area="Chithirapuram",
                                         kind="homestay", price_range="₹3000-5000", nightly_estimate=4000)],
                        booking_advice="Book a month ahead.").model_dump(),
        "packing": minimal(s.PackingList, categories=[minimal(s.PackingCategory, category="Clothing",
                                                              items=["Light jacket"])]).model_dump(),
        "budget": minimal(s.BudgetReport, currency="INR", lines=[budget_line], total_low=12000, total_high=20000,
                          per_person_low=6000, per_person_high=10000, fits_budget="No budget given.").model_dump(),
        "document": minimal(s.TripDocument, title="Munnar: Tea Hills Escape", subtitle="5 days for two",
                            executive_summary="A relaxed trip.", highlights=["Sunrise at Kolukkumalai"],
                            key_alerts=["Landslide warning"], before_you_go=["Book the Eravikulam shuttle"]
                            ).model_dump(),
        "feedback": [],
        "errors": [],
    }
