"""Structured outputs produced by the agents.

Unknown values use "" / 0 / [] rather than None, which keeps the JSON schemas
sent to Claude's structured-output mode simple.
"""

from typing import Literal

from pydantic import BaseModel, Field


class TripRequest(BaseModel):
    destination: str = Field(description="Main destination, e.g. 'Munnar, Kerala'. Empty if not given.")
    country: str = Field(description="Country of the destination.")
    origin: str = Field(description="Where the travellers start from; empty if unknown.")
    nationality: str = Field(description="Travellers' nationality; empty if unknown.")
    start_date: str = Field(description="ISO date YYYY-MM-DD, or empty.")
    end_date: str = Field(description="ISO date YYYY-MM-DD, or empty.")
    duration_days: int = Field(description="Number of days; 0 if unknown.")
    travel_month: str = Field(description="Month of travel if known, e.g. 'March'; empty otherwise.")
    travellers: int = Field(description="Number of people travelling (default 1).")
    traveller_profile: str = Field(description="e.g. solo, couple, family with young kids, friends.")
    budget_level: Literal["budget", "mid-range", "luxury"]
    budget_amount: float = Field(description="Total trip budget in `currency`; 0 if not given.")
    currency: str = Field(description="ISO 4217 code of the user's currency, default USD.")
    interests: list[str]
    pace: Literal["relaxed", "moderate", "packed"]
    special_requirements: str = Field(description="Diet, mobility, kids, etc.; empty if none.")
    missing_info: list[str] = Field(description="Questions to ask the user for critical missing details.")


class Place(BaseModel):
    name: str
    category: str = Field(description="sight, nature, food, culture, activity, neighbourhood, ...")
    description: str
    why_visit: str
    area: str = Field(description="Neighbourhood or locality, used to group places by day.")
    best_time_of_day: str
    entry_fee: str
    tips: str
    suggested_hours: float


class DestinationReport(BaseModel):
    overview: str
    best_time_summary: str
    travel_dates_assessment: str = Field(description="How the chosen dates compare; or the recommended month.")
    seasonal_notes: str
    best_months: list[str]
    months_to_avoid: list[str]
    top_places: list[Place]
    hidden_gems: list[Place]
    food_to_try: list[str]
    local_experiences: list[str]
    etiquette_tips: list[str]
    sources: list[str]


class NewsItem(BaseModel):
    title: str
    summary: str
    category: Literal["weather", "safety", "transport", "health", "event", "political", "other"]
    severity: Literal["info", "advisory", "warning", "critical"]
    date: str
    source_url: str
    impact_on_trip: str


class NewsReport(BaseModel):
    overall_status: Literal["all_clear", "caution", "reconsider"]
    status_summary: str
    weather_outlook: str
    alerts: list[NewsItem]
    events_during_trip: list[NewsItem]
    sources: list[str]


class LogisticsReport(BaseModel):
    getting_there: list[str]
    getting_around: list[str]
    visa_and_entry: str
    travel_advisory: str
    health_and_safety: list[str]
    money_and_payments: str
    connectivity: str
    power_plugs: str
    emergency_numbers: list[str]
    language_tips: list[str]
    sources: list[str]


class Activity(BaseModel):
    time_slot: str = Field(description="Morning / Afternoon / Evening or a time range.")
    title: str
    description: str
    place_name: str
    area: str
    duration_hours: float
    est_cost_per_person: float = Field(description="In the user's currency; 0 if free.")
    notes: str


class DayPlan(BaseModel):
    day_number: int
    date: str
    title: str
    area_focus: str
    weather_note: str
    activities: list[Activity]
    meals: list[str]
    travel_notes: str


class Itinerary(BaseModel):
    summary: str
    pace_notes: str
    days: list[DayPlan]
    rainy_day_alternatives: list[str]


class StayArea(BaseModel):
    area: str
    why: str
    best_for: str


class StayOption(BaseModel):
    name: str
    area: str
    kind: str = Field(description="hotel, guesthouse, homestay, resort, hostel, ...")
    price_range: str
    nightly_estimate: float = Field(description="Typical price per night in the user's currency.")
    why: str
    booking_tip: str


class StayReport(BaseModel):
    recommended_areas: list[StayArea]
    options: list[StayOption]
    booking_advice: str
    sources: list[str]


class PackingCategory(BaseModel):
    category: str
    items: list[str]


class PackingList(BaseModel):
    categories: list[PackingCategory]
    notes: str


class BudgetLine(BaseModel):
    category: str
    description: str
    amount_low: float = Field(description="Whole-group total for the trip, user's currency.")
    amount_high: float
    notes: str


class BudgetReport(BaseModel):
    currency: str
    lines: list[BudgetLine]
    total_low: float = Field(description="Computed by code; any value is fine.")
    total_high: float
    per_person_low: float
    per_person_high: float
    exchange_rate_note: str
    fits_budget: str
    money_saving_tips: list[str]


class TripDocument(BaseModel):
    title: str
    subtitle: str
    executive_summary: str
    highlights: list[str]
    key_alerts: list[str]
    before_you_go: list[str]
    closing_note: str


AgentName = Literal["trip", "destination", "news", "logistics", "itinerary", "stay", "packing", "budget", "pdf"]


class RevisionPlan(BaseModel):
    agents: list[AgentName] = Field(description="Agents whose output must change to apply the feedback.")
    instructions: str = Field(description="Concrete instructions for those agents.")
