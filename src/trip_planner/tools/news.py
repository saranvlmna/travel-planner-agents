"""Recent news articles from the GDELT DOC 2.0 API."""

from trip_planner.tools.http import error, get_json

URL = "https://api.gdeltproject.org/api/v2/doc/doc"


def recent_news(query: str, days: int = 14, limit: int = 20) -> list[dict] | dict:
    params = {
        "query": f'"{query}" sourcelang:english',
        "mode": "artlist", "format": "json", "sort": "datedesc",
        "timespan": f"{days}d", "maxrecords": limit,
    }
    try:
        data = get_json(URL, params)
    except Exception as exc:  # noqa: BLE001 - GDELT rate-limits and sometimes returns non-JSON text
        return error("News search unavailable", exc)
    return [
        {"title": a.get("title"), "url": a.get("url"), "domain": a.get("domain"), "published": a.get("seendate")}
        for a in (data.get("articles") or [])
    ]
