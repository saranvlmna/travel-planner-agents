from tests.fakes import minimal, sample_trip
from trip_planner import llm
from trip_planner.agents import budget
from trip_planner.schemas import BudgetLine, BudgetReport


def _report(**kw):
    lines = [BudgetLine(category="Stay", description="", amount_low=100, amount_high=200, notes=""),
             BudgetLine(category="Food", description="", amount_low=50, amount_high=75, notes="")]
    return minimal(BudgetReport, lines=lines, total_low=999, total_high=999, currency="INR", **kw)


def test_compute_totals_ignores_model_arithmetic():
    result = budget.compute_totals(_report(), travellers=2)
    assert result.total_low == 150
    assert result.total_high == 275
    assert result.per_person_low == 75
    assert result.per_person_high == 137.5


def test_budget_over_budget_flag():
    result = budget.compute_totals(_report(fits_budget="Looks tight."), travellers=2, budget_amount=200)
    assert result.fits_budget.startswith("Over budget")
    assert "Looks tight." in result.fits_budget


def test_budget_within_budget_flag():
    assert budget.compute_totals(_report(), travellers=1, budget_amount=500).fits_budget.startswith("Within budget")


def test_budget_node_uses_code_totals(monkeypatch):
    monkeypatch.setattr(llm, "structured", lambda *a, **k: _report())
    out = budget.budget_node({"trip": sample_trip(travellers=2)})
    assert out["budget"]["total_high"] == 275
