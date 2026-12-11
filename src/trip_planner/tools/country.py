"""Country facts from offline CLDR data (Babel): name, currencies, official languages.

REST Countries was the plan's source, but v3.1 is deprecated and v5 needs an API key.
"""

from datetime import date

from babel import Locale
from babel.languages import get_official_languages
from babel.numbers import get_currency_name, get_currency_symbol, get_territory_currencies

from trip_planner.tools.http import error

_EN = Locale("en")


def _territory_code(country: str) -> str | None:
    value = country.strip()
    if len(value) == 2 and value.upper() in _EN.territories:
        return value.upper()
    lowered = value.lower()
    for code, name in _EN.territories.items():
        if len(code) == 2 and name.lower() == lowered:
            return code
    return None


def country_info(country: str) -> dict:
    """`country` is an ISO 3166 alpha-2 code or an English country name."""
    code = _territory_code(country)
    if not code:
        return error(f"Country not found: {country}")
    currencies = get_territory_currencies(code, date.today()) or []
    languages = get_official_languages(code, de_facto=True) or ()
    return {
        "name": _EN.territories[code],
        "code": code,
        "currencies": [
            {"code": cur, "name": get_currency_name(cur, locale="en"), "symbol": get_currency_symbol(cur, locale="en")}
            for cur in currencies
        ],
        "languages": [_EN.languages.get(lang, lang) for lang in languages],
    }
