from datetime import date, timedelta

import httpx
import respx

from trip_planner.tools import country, currency, geo, guide, news, weather

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"


def _geo_result(name, country_name, code):
    return {"name": name, "latitude": 10.09, "longitude": 77.06, "country": country_name,
            "country_code": code, "admin1": "Kerala", "timezone": "Asia/Kolkata"}


@respx.mock
def test_geocode_prefers_matching_country():
    respx.get(GEO_URL).mock(return_value=httpx.Response(200, json={"results": [
        _geo_result("Munnar", "Elsewhere", "XX"), _geo_result("Munnar", "India", "IN")]}))
    result = geo.geocode("Munnar", country="India")
    assert result["country_code"] == "IN"


@respx.mock
def test_geocode_falls_back_to_first_part():
    def handler(request):
        if request.url.params["name"] == "Munnar":
            return httpx.Response(200, json={"results": [_geo_result("Munnar", "India", "IN")]})
        return httpx.Response(200, json={})
    respx.get(GEO_URL).mock(side_effect=handler)
    assert geo.geocode("Munnar, Kerala")["name"] == "Munnar"


@respx.mock
def test_geocode_not_found_returns_error():
    respx.get(GEO_URL).mock(return_value=httpx.Response(200, json={}))
    assert "error" in geo.geocode("Nowhereville, Atlantis")


@respx.mock
def test_climate_by_month_averages():
    start, end = date(2024, 1, 1), date(2025, 12, 31)
    days = [(start + timedelta(n)).isoformat() for n in range((end - start).days + 1)]
    respx.get("https://archive-api.open-meteo.com/v1/archive").mock(return_value=httpx.Response(200, json={
        "daily": {"time": days, "temperature_2m_max": [30.0] * len(days),
                  "temperature_2m_min": [20.0] * len(days), "precipitation_sum": [2.0] * len(days)}}))
    rows = weather.climate_by_month(10.0, 77.0, today=date(2026, 12, 11))
    assert len(rows) == 12
    jan = rows[0]
    assert jan["month"] == "Jan"
    assert jan["avg_high_c"] == 30.0
    assert jan["avg_low_c"] == 20.0
    assert jan["rainy_days"] == 31.0
    assert jan["rain_mm"] == 62.0
    request = respx.calls.last.request
    assert request.url.params["start_date"] == "2024-01-01"
    assert request.url.params["end_date"] == "2025-12-31"


@respx.mock
def test_forecast_maps_weather_codes():
    respx.get("https://api.open-meteo.com/v1/forecast").mock(return_value=httpx.Response(200, json={
        "daily": {"time": ["2026-12-12", "2026-12-13"], "weather_code": [63, 95],
                  "temperature_2m_max": [25, 24], "temperature_2m_min": [15, 14],
                  "precipitation_probability_max": [80, 90], "precipitation_sum": [12.0, 20.0],
                  "wind_speed_10m_max": [10, 30]}}))
    rows = weather.forecast(10.0, 77.0, date(2026, 12, 12), date(2026, 12, 13))
    assert [r["summary"] for r in rows] == ["Rain", "Thunderstorm"]
    assert rows[0]["rain_chance_pct"] == 80


@respx.mock
def test_travel_guide_splits_sections():
    extract = "Intro text\n== See ==\nTea museum\n== Eat ==\nAppam\n== Sleep ==\nHotels"
    respx.get("https://en.wikivoyage.org/w/api.php").mock(return_value=httpx.Response(200, json={
        "query": {"pages": {"1": {"title": "Munnar", "extract": extract}}}}))
    result = guide.travel_guide("Munnar", sections=["See", "Eat"])
    assert result["sections"] == {"See": "Tea museum", "Eat": "Appam"}
    assert result["url"].endswith("Munnar")


@respx.mock
def test_travel_guide_shares_budget_between_sections():
    extract = "== See ==\n" + "x" * 20000 + "\n== Eat ==\nAppam"
    respx.get("https://en.wikivoyage.org/w/api.php").mock(return_value=httpx.Response(200, json={
        "query": {"pages": {"1": {"title": "Munnar", "extract": extract}}}}))
    result = guide.travel_guide("Munnar", sections=["See", "Eat"])
    assert result["sections"]["Eat"] == "Appam"


@respx.mock
def test_travel_guide_caps_text():
    extract = "== See ==\n" + "x" * 20000 + "\n== Eat ==\nAppam"
    respx.get("https://en.wikivoyage.org/w/api.php").mock(return_value=httpx.Response(200, json={
        "query": {"pages": {"1": {"title": "Munnar", "extract": extract}}}}))
    result = guide.travel_guide("Munnar", sections=["See", "Eat"])
    assert sum(len(t) for t in result["sections"].values()) <= 12000


@respx.mock
def test_travel_guide_missing_page_returns_error():
    respx.get("https://en.wikivoyage.org/w/api.php").mock(return_value=httpx.Response(200, json={
        "query": {"pages": {"-1": {"title": "Nowhere", "missing": ""}}}}))
    assert "error" in guide.travel_guide("Nowhere")


@respx.mock
def test_gdelt_rate_limited_returns_error():
    respx.get("https://api.gdeltproject.org/api/v2/doc/doc").mock(return_value=httpx.Response(429, text="slow down"))
    assert "error" in news.recent_news("Munnar")


@respx.mock
def test_gdelt_parses_articles():
    respx.get("https://api.gdeltproject.org/api/v2/doc/doc").mock(return_value=httpx.Response(200, json={
        "articles": [{"title": "Heavy rain in Idukki", "url": "https://example.com/a",
                      "domain": "example.com", "seendate": "20261210T080000Z"}]}))
    result = news.recent_news("Munnar")
    assert result == [{"title": "Heavy rain in Idukki", "url": "https://example.com/a",
                       "domain": "example.com", "published": "20261210T080000Z"}]


@respx.mock
def test_exchange_rate_same_currency_no_request():
    route = respx.get(url__regex=r".*")
    assert currency.exchange_rate("INR", "inr")["rate"] == 1.0
    assert not route.called


@respx.mock
def test_exchange_rate_falls_back():
    respx.get("https://api.frankfurter.app/latest").mock(return_value=httpx.Response(404, json={}))
    respx.get("https://open.er-api.com/v6/latest/VND").mock(return_value=httpx.Response(200, json={
        "result": "success", "time_last_update_utc": "Thu, 10 Dec 2026", "rates": {"USD": 0.00004}}))
    result = currency.exchange_rate("VND", "USD")
    assert result["rate"] == 0.00004
    assert result["source"] == "open.er-api.com"


def test_country_info_by_code():
    info = country.country_info("IN")
    assert info["code"] == "IN"
    assert info["name"] == "India"
    assert info["currencies"][0]["code"] == "INR"
    assert "Hindi" in info["languages"]


def test_country_info_by_name():
    assert country.country_info("japan")["currencies"][0]["code"] == "JPY"


def test_country_info_unknown_returns_error():
    assert "error" in country.country_info("Atlantis")


def test_tool_wrappers_return_json(monkeypatch):
    import json

    from trip_planner.tools import langchain_tools as lt

    monkeypatch.setattr(guide, "travel_guide", lambda place, sections=None: {"title": place})
    assert json.loads(lt.travel_guide_tool.invoke({"place": "Munnar"}))["title"] == "Munnar"

    far = (date.today() + timedelta(days=40)).isoformat()
    out = lt.weather_forecast_tool.invoke({"latitude": 10.0, "longitude": 77.0, "start_date": far, "end_date": far})
    assert "error" in out


def test_web_search_spec():
    from trip_planner.tools.langchain_tools import WEB_SEARCH

    assert WEB_SEARCH == {"type": "web_search_20260318", "name": "web_search", "max_uses": 6}


@respx.mock
def test_geocode_without_country_match_is_not_found():
    respx.get(GEO_URL).mock(return_value=httpx.Response(200, json={"results": [
        _geo_result("Munnar", "Elsewhere", "XX")]}))
    assert "error" in geo.geocode("Munnar", country="India")
