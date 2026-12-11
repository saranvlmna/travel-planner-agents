"""Exchange rates: Frankfurter (ECB), falling back to open.er-api.com."""

from trip_planner.tools.http import error, get_json


def exchange_rate(base: str, target: str) -> dict:
    base, target = base.strip().upper(), target.strip().upper()
    if base == target:
        return {"base": base, "target": target, "rate": 1.0, "date": "", "source": "same currency"}
    try:
        data = get_json("https://api.frankfurter.app/latest", {"from": base, "to": target})
        return {"base": base, "target": target, "rate": data["rates"][target], "date": data.get("date", ""),
                "source": "frankfurter.app"}
    except Exception:  # noqa: BLE001 - Frankfurter covers ~30 currencies; fall through
        pass
    try:
        data = get_json(f"https://open.er-api.com/v6/latest/{base}")
        return {"base": base, "target": target, "rate": data["rates"][target],
                "date": data.get("time_last_update_utc", ""), "source": "open.er-api.com"}
    except Exception as exc:  # noqa: BLE001
        return error(f"Exchange rate {base}->{target} unavailable", exc)
