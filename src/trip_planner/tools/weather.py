"""Climate history and short-range forecast (Open-Meteo)."""

from collections import defaultdict
from datetime import date

from trip_planner.tools.http import error, get_json

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def describe_code(code: int | None) -> str:
    """WMO weather code → short text."""
    if code is None:
        return "Unknown"
    if code == 0:
        return "Clear"
    if code in (1, 2, 3):
        return "Partly cloudy"
    if code in (45, 48):
        return "Fog"
    if 51 <= code <= 57:
        return "Drizzle"
    if 61 <= code <= 67:
        return "Rain"
    if 71 <= code <= 77:
        return "Snow"
    if 80 <= code <= 82:
        return "Rain showers"
    if 85 <= code <= 86:
        return "Snow showers"
    if 95 <= code <= 99:
        return "Thunderstorm"
    return "Unknown"


def _avg(values: list[float]) -> float:
    return round(sum(values) / len(values), 1) if values else 0.0


def climate_by_month(lat: float, lon: float, today: date) -> list[dict] | dict:
    """Monthly averages over the two full calendar years before `today`."""
    first_year = today.year - 2
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": f"{first_year}-01-01",
        "end_date": f"{today.year - 1}-12-31",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "timezone": "auto",
    }
    try:
        daily = get_json(ARCHIVE_URL, params)["daily"]
    except Exception as exc:  # noqa: BLE001
        return error("Climate history unavailable", exc)

    highs, lows = defaultdict(list), defaultdict(list)
    rain_total = defaultdict(float)  # (year, month) -> mm
    rainy_days = defaultdict(int)  # (year, month) -> days >= 1mm
    for day, hi, lo, rain in zip(
        daily["time"], daily["temperature_2m_max"], daily["temperature_2m_min"], daily["precipitation_sum"]
    ):
        year, month = int(day[:4]), int(day[5:7])
        if hi is not None:
            highs[month].append(hi)
        if lo is not None:
            lows[month].append(lo)
        if rain is not None:
            rain_total[(year, month)] += rain
            rainy_days[(year, month)] += 1 if rain >= 1.0 else 0

    rows = []
    for month in range(1, 13):
        years = [key for key in rain_total if key[1] == month]
        rows.append({
            "month": MONTHS[month - 1],
            "avg_high_c": _avg(highs[month]),
            "avg_low_c": _avg(lows[month]),
            "rain_mm": _avg([rain_total[key] for key in years]),
            "rainy_days": _avg([float(rainy_days[key]) for key in years]),
        })
    return rows


def forecast(lat: float, lon: float, start: date, end: date) -> list[dict] | dict:
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
        "precipitation_probability_max,precipitation_sum,wind_speed_10m_max",
        "timezone": "auto",
    }
    try:
        daily = get_json(FORECAST_URL, params)["daily"]
    except Exception as exc:  # noqa: BLE001
        return error("Forecast unavailable", exc)
    rows = []
    for i, day in enumerate(daily["time"]):
        rows.append({
            "date": day,
            "summary": describe_code(daily["weather_code"][i]),
            "high_c": daily["temperature_2m_max"][i],
            "low_c": daily["temperature_2m_min"][i],
            "rain_chance_pct": daily["precipitation_probability_max"][i],
            "rain_mm": daily["precipitation_sum"][i],
            "wind_kmh": daily["wind_speed_10m_max"][i],
        })
    return rows
