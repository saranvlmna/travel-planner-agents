"""Place name → coordinates (Open-Meteo geocoding)."""

from trip_planner.tools.http import error, get_json

URL = "https://geocoding-api.open-meteo.com/v1/search"
FIELDS = ("name", "latitude", "longitude", "country", "country_code", "admin1", "timezone")


def _search(name: str) -> list[dict]:
    data = get_json(URL, {"name": name, "count": 5, "language": "en", "format": "json"})
    return data.get("results") or []


def geocode(place: str, country: str = "") -> dict:
    candidates = [place.strip()]
    first = place.split(",")[0].strip()
    if first and first != candidates[0]:
        candidates.append(first)
    try:
        for name in candidates:
            results = _search(name)
            if not results:
                continue
            if country.strip():
                wanted = country.strip().lower()
                match = next((r for r in results if (r.get("country") or "").lower() == wanted), None)
                if match is None:
                    continue  # same-named place elsewhere: don't silently use another country's data
            else:
                match = results[0]
            return {key: match.get(key) for key in FIELDS}
    except Exception as exc:  # noqa: BLE001 - tools never raise
        return error(f"Geocoding failed for {place}", exc)
    return error(f"Location not found: {place}")
