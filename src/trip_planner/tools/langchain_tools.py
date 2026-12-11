"""Tools the research agents can call, plus Claude's server-side web search."""

import json
from datetime import date, timedelta

from langchain_core.tools import tool

from trip_planner import config
from trip_planner.tools import currency, guide, news, weather

WEB_SEARCH = {"type": "web_search_20260318", "name": "web_search", "max_uses": config.WEB_SEARCH_MAX_USES}


def _json(result) -> str:
    return json.dumps(result, ensure_ascii=False)


@tool
def travel_guide_tool(place: str, sections: list[str] | None = None) -> str:
    """Read the Wikivoyage travel guide for a city or region.

    Call this first when researching what to see, do and eat in a place, how to get
    there and around, and local safety notes. `sections` can narrow it down, e.g.
    ["See", "Do", "Eat"], ["Get in", "Get around"], ["Stay safe"], ["Sleep"].
    """
    return _json(guide.travel_guide(place, sections))


@tool
def recent_news_tool(query: str, days: int = 14) -> str:
    """List recent English-language news articles (titles, links, dates) about a place.

    Call this to find recent incidents, disruptions, weather events or happenings at the
    destination; then use web search to read details of anything relevant.
    """
    return _json(news.recent_news(query, days=days))


@tool
def weather_forecast_tool(latitude: float, longitude: float, start_date: str, end_date: str) -> str:
    """Daily weather forecast (YYYY-MM-DD dates) for up to 16 days ahead.

    Call this when the trip dates fall within the next 16 days to check expected
    temperature, rain and wind. Dates further out return an error.
    """
    try:
        start, end = date.fromisoformat(start_date), date.fromisoformat(end_date)
    except ValueError as exc:
        return _json({"error": f"Invalid date: {exc}"})
    today = date.today()
    last = today + timedelta(days=config.FORECAST_WINDOW_DAYS)
    if start < today or start > last:
        return _json({"error": f"Forecast only covers {today} to {last}."})
    return _json(weather.forecast(latitude, longitude, start, min(end, last)))


@tool
def exchange_rate_tool(base: str, target: str) -> str:
    """Current exchange rate between two ISO currency codes, e.g. base="INR", target="USD".

    Call this to convert local prices into the traveller's currency.
    """
    return _json(currency.exchange_rate(base, target))


DESTINATION_TOOLS = [travel_guide_tool]
NEWS_TOOLS = [recent_news_tool, weather_forecast_tool]
LOGISTICS_TOOLS = [travel_guide_tool]
STAY_TOOLS = [travel_guide_tool, exchange_rate_tool]
