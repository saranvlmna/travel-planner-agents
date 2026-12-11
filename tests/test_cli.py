import anthropic
import httpx

from trip_planner import cli, schemas


def _answers(monkeypatch, *answers):
    queue = list(answers)
    asked = []

    def fake_ask(prompt, *a, **k):
        asked.append(str(prompt))
        return queue.pop(0)

    monkeypatch.setattr(cli.Prompt, "ask", fake_ask)
    return asked


def test_cli_auto_approve_prints_pdf_path(offline, capsys):
    assert cli.main(["3 days in Munnar", "--yes"]) == 0
    out = capsys.readouterr().out
    assert ".pdf" in out
    assert "Destination agent" in out


def test_cli_review_feedback_then_approve(offline, monkeypatch, capsys):
    _answers(monkeypatch, "make day 2 relaxed", "")
    assert cli.main(["5 days in Munnar"]) == 0
    out = capsys.readouterr().out
    assert ".pdf" in out
    assert offline.runs["Itinerary"] == 2


def test_cli_asks_for_description_and_clarifies(offline, monkeypatch, capsys):
    from tests.fakes import sample_trip

    offline.trips = [sample_trip(duration_days=0, missing_info=["How many days?"]), sample_trip()]
    asked = _answers(monkeypatch, "Munnar trip", "5 days", "")
    assert cli.main([]) == 0
    assert "How many days?" in capsys.readouterr().out
    assert len(asked) == 3


def test_cli_auth_error_exit_code(offline, monkeypatch, capsys):
    response = httpx.Response(401, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))

    def denied(schema, *a, **k):
        raise anthropic.AuthenticationError("invalid x-api-key", response=response, body=None)

    monkeypatch.setattr("trip_planner.llm.structured", denied)
    assert cli.main(["3 days in Munnar", "--yes"]) == 1
    assert "ant auth login" in capsys.readouterr().out


def test_cli_missing_credentials_exit_code(offline, monkeypatch, capsys):
    def missing(*a, **k):
        raise TypeError("Anthropic authentication failed: no API key")

    monkeypatch.setattr("trip_planner.llm.structured", missing)
    assert cli.main(["3 days in Munnar", "--yes"]) == 1
    assert "ant auth login" in capsys.readouterr().out


def test_cli_trip_planner_error(offline, monkeypatch, capsys):
    def refused(*a, **k):
        raise cli.TripPlannerError("Claude declined this request.")

    monkeypatch.setattr("trip_planner.llm.structured", refused)
    assert cli.main(["3 days in Munnar", "--yes"]) == 1
    assert "Claude declined" in capsys.readouterr().out


def test_cli_api_error_shows_message(offline, monkeypatch, capsys):
    response = httpx.Response(400, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))

    def broke(*a, **k):
        raise anthropic.BadRequestError("Your credit balance is too low to access the Anthropic API.",
                                        response=response, body=None)

    monkeypatch.setattr("trip_planner.llm.structured", broke)
    assert cli.main(["3 days in Munnar", "--yes"]) == 1
    out = capsys.readouterr().out
    assert "credit balance is too low" in out
    assert "Traceback" not in out


def test_cli_connection_error_shows_message(offline, monkeypatch, capsys):
    def offline_err(*a, **k):
        raise anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))

    monkeypatch.setattr("trip_planner.llm.structured", offline_err)
    assert cli.main(["3 days in Munnar", "--yes"]) == 1
    assert "connect" in capsys.readouterr().out.lower()


def test_cli_ctrl_c_exits_immediately(offline, monkeypatch, capsys):
    import pytest

    def interrupted(*a, **k):
        raise KeyboardInterrupt

    exits = []

    def fake_exit(code):
        exits.append(code)
        raise SystemExit(code)

    monkeypatch.setattr("trip_planner.llm.structured", interrupted)
    monkeypatch.setattr(cli.os, "_exit", fake_exit)
    with pytest.raises(SystemExit):
        cli.main(["3 days in Munnar", "--yes"])
    assert exits == [130]
    assert "Cancelled" in capsys.readouterr().out


def test_cli_prints_model_text_with_markup_safely(offline, monkeypatch, capsys):
    offline.canned["itinerary"]["days"][0]["title"] = "Tea [/estate] walk [bold]"
    _answers(monkeypatch, "")
    assert cli.main(["5 days in Munnar"]) == 0
    assert "Tea [/estate] walk [bold]" in capsys.readouterr().out
