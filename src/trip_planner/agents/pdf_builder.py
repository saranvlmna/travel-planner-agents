"""PDF builder agent: Claude writes the narrative, ReportLab renders the full plan."""

import re
from datetime import datetime

from trip_planner import config, llm
from trip_planner.agents.nodes_util import FATAL, revision_context
from trip_planner.pdf.render import render_pdf
from trip_planner.prompts import section, trip_context
from trip_planner.schemas import TripDocument
from trip_planner.state import TripState, dump

SYSTEM = """You are the editor who writes the final trip-plan document. From the team's results, write:
- title: short and evocative, naming the destination; subtitle: duration, travellers and the trip's theme.
- executive_summary: one warm, specific paragraph (4-6 sentences) on what this trip is and why the plan works.
- highlights: 4-6 standout moments from the itinerary.
- key_alerts: the things the traveller must not miss (serious news alerts, weather risks, entry rules, bookings
  that sell out). Empty if there are none.
- before_you_go: a checklist of concrete actions (bookings, documents, apps, cash, vaccinations) with timing.
- closing_note: one or two friendly sentences.
Only use facts from the team's results."""

SECTIONS = ("destination", "news", "logistics", "itinerary", "stay", "packing", "budget")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "trip"


def _fallback_document(trip: dict) -> TripDocument:
    return TripDocument(
        title=f"Trip plan: {trip.get('destination', '')}",
        subtitle=f"{trip.get('duration_days')} days · {trip.get('travellers')} traveller(s)",
        executive_summary="", highlights=[], key_alerts=[], before_you_go=[], closing_note="",
    )


def pdf_node(state: TripState) -> dict:
    trip = state.get("trip") or {}
    errors: list[str] = []
    prompt = "\n\n".join([trip_context(trip)] + [section(key.title(), state.get(key)) for key in SECTIONS])
    prompt += revision_context(state, "document")
    try:
        document = llm.structured(TripDocument, SYSTEM, prompt, effort="medium")
    except FATAL:
        raise
    except Exception as exc:  # noqa: BLE001 - the PDF must still be produced
        errors.append(f"pdf: {exc}")
        document = _fallback_document(trip)

    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    path = config.OUTPUT_DIR / f"{slug(trip.get('destination', 'trip'))}-{stamp}.pdf"
    doc_dict = dump(document)
    render_pdf({**state, "document": doc_dict}, path)
    return {"document": doc_dict, "pdf_path": str(path), "errors": errors}
