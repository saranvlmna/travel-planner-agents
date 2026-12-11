import pytest

from tests.fakes import full_state
from trip_planner import config, llm
from trip_planner.agents import pdf_builder
from trip_planner.pdf.render import render_pdf


def _check_pdf(path):
    data = path.read_bytes()
    assert data.startswith(b"%PDF")
    assert len(data) > 5000


def test_render_creates_pdf(tmp_path):
    path = render_pdf(full_state(), tmp_path / "plan.pdf")
    _check_pdf(path)


def test_render_with_missing_sections(tmp_path):
    state = full_state() | {"news": {}, "stay": {}, "packing": {}, "forecast": [], "errors": ["news: boom"]}
    _check_pdf(render_pdf(state, tmp_path / "plan.pdf"))


def test_render_handles_non_latin_text(tmp_path):
    state = full_state()
    places = state["destination"]["top_places"]
    places[0]["name"] = "京都"
    places[0]["description"] = "മൂന്നാർ 🌄 sunrise"
    _check_pdf(render_pdf(state, tmp_path / "plan.pdf"))


def test_render_handles_non_latin_text_without_unicode_font(tmp_path, monkeypatch):
    from trip_planner.pdf import render

    monkeypatch.setattr(render, "UNICODE_FONTS", [])
    state = full_state()
    state["destination"]["top_places"][0]["name"] = "京都 🌄"
    _check_pdf(render_pdf(state, tmp_path / "plan.pdf"))


def test_render_escapes_markup(tmp_path):
    state = full_state()
    state["destination"]["overview"] = "<b>Tea & coffee</b> <unclosed"
    _check_pdf(render_pdf(state, tmp_path / "plan.pdf"))


def test_pdf_node_writes_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    state = full_state()
    monkeypatch.setattr(llm, "structured", lambda *a, **k: __import__("trip_planner.schemas", fromlist=["x"])
                        .TripDocument(**state["document"]))
    out = pdf_builder.pdf_node(state)
    assert out["pdf_path"].startswith(str(tmp_path))
    assert out["pdf_path"].endswith(".pdf") and "munnar" in out["pdf_path"]
    assert out["document"]["title"] == "Munnar: Tea Hills Escape"


def test_pdf_node_falls_back_when_document_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)

    def boom(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(llm, "structured", boom)
    out = pdf_builder.pdf_node(full_state())
    _check_pdf(__import__("pathlib").Path(out["pdf_path"]))
    assert out["errors"] == ["pdf: down"]


def test_clean_only_emits_supported_glyphs():
    from trip_planner.pdf.render import _Fonts

    fonts = _Fonts()
    out = fonts.clean("Entry ₹200, ₫50000 京都")
    assert "200" in out and "50000" in out
    assert all(fonts.supports(ch) for ch in out), [ch for ch in out if not fonts.supports(ch)]
    if not fonts.supports("₹"):
        assert "Rs 200" in out
