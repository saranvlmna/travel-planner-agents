"""Shared HTTP client."""

import httpx

from trip_planner import config

_client = httpx.Client(
    timeout=config.HTTP_TIMEOUT,
    headers={"User-Agent": config.USER_AGENT},
    follow_redirects=True,
)


def get_json(url: str, params: dict | None = None) -> dict | list:
    """GET and decode JSON; raises httpx.HTTPError or ValueError on failure."""
    response = _client.get(url, params=params)
    response.raise_for_status()
    return response.json()


def error(message: str, exc: Exception | None = None) -> dict:
    return {"error": f"{message}: {exc}" if exc else message}
