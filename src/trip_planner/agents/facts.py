"""Facts step (no LLM): location, climate, forecast, country and exchange rate."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

from trip_planner import config
from trip_planner.state import TripState
from trip_planner.tools import country, currency, geo, weather


def _forecast_range(trip: dict, today: date) -> tuple[date, date] | None:
    """Dates to forecast, or None when the trip doesn't start within the forecast window."""
    try:
        start = date.fromisoformat(trip.get("start_date") or "")
    except ValueError:
        return None
    last = today + timedelta(days=config.FORECAST_WINDOW_DAYS)
    if not today <= start <= last:
        return None
    try:
        end = date.fromisoformat(trip.get("end_date") or "")
    except ValueError:
        end = start + timedelta(days=max(trip.get("duration_days") or 1, 1) - 1)
    return start, min(max(end, start), last)


def _ok(result, errors: list[str], empty):
    if isinstance(result, dict) and "error" in result:
        errors.append(f"facts: {result['error']}")
        return empty
    return result


def facts_node(state: TripState) -> dict:
    trip = state["trip"]
    today = date.today()
    errors: list[str] = []

    location = _ok(geo.geocode(trip["destination"], trip.get("country", "")), errors, {})
    window = _forecast_range(trip, today)

    with ThreadPoolExecutor(max_workers=3) as pool:
        climate_job = forecast_job = None
        if location:
            lat, lon = location["latitude"], location["longitude"]
            climate_job = pool.submit(weather.climate_by_month, lat, lon, today)
            if window:
                forecast_job = pool.submit(weather.forecast, lat, lon, *window)
        country_job = pool.submit(country.country_info, location.get("country_code") or trip.get("country", ""))

        climate = _ok(climate_job.result(), errors, []) if climate_job else []
        forecast = _ok(forecast_job.result(), errors, []) if forecast_job else []
        info = _ok(country_job.result(), errors, {})

    exchange: dict = {}
    local = (info.get("currencies") or [{}])[0].get("code")
    if local and trip.get("currency"):
        exchange = _ok(currency.exchange_rate(local, trip["currency"]), errors, {})

    return {
        "location": location,
        "climate": climate,
        "forecast": forecast,
        "country": info,
        "exchange": exchange,
        "errors": errors,
    }
