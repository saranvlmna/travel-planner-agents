"""Render the trip plan to PDF with ReportLab (deterministic: no LLM here)."""

import re
from datetime import date
from pathlib import Path
from urllib.parse import quote_plus
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from trip_planner.state import TripState

UNICODE_FONTS = [
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
ACCENT = colors.HexColor("#1f6f5c")
MUTED = colors.HexColor("#5f6b6a")
LIGHT = colors.HexColor("#eef5f3")
WARN_BG = colors.HexColor("#fdecea")
WARN = colors.HexColor("#b3261e")
CAUTION_BG = colors.HexColor("#fff4e0")
DISCLAIMER = "AI-generated plan — verify bookings, visas and advisories with official sources"
_ASTRAL = re.compile(r"[\U00010000-\U0010FFFF]")  # emoji etc.; no PDF font here has them


# Text stand-ins for symbols that fonts often lack (e.g. ₹ is newer than Arial Unicode).
SUBSTITUTES = {"₹": "Rs ", "₫": "VND ", "₺": "TRY ", "₽": "RUB ", "₴": "UAH ", "₸": "KZT ", "₾": "GEL ",
               "☐": "[ ]", "–": "-", "—": "-", "’": "'", "‘": "'", "“": '"', "”": '"', "…": "..."}


class _Fonts:
    def __init__(self) -> None:
        self.unicode = False
        self.glyphs: set[int] = set()
        self.regular, self.bold = "Helvetica", "Helvetica-Bold"
        for path in UNICODE_FONTS:
            if Path(path).exists():
                try:
                    if "TripSans" not in pdfmetrics.getRegisteredFontNames():
                        pdfmetrics.registerFont(TTFont("TripSans", path))
                        pdfmetrics.registerFontFamily(
                            "TripSans", normal="TripSans", bold="TripSans", italic="TripSans", boldItalic="TripSans"
                        )
                    self.glyphs = set(pdfmetrics.getFont("TripSans").face.charToGlyph)
                    self.unicode = True
                    self.regular = self.bold = "TripSans"
                    break
                except Exception:  # noqa: BLE001 - a broken font file just means fallback
                    continue

    def supports(self, ch: str) -> bool:
        if ch in "\n\t":
            return True
        if self.unicode:
            return ord(ch) in self.glyphs
        try:
            ch.encode("cp1252")
            return True
        except UnicodeEncodeError:
            return False

    def _fit(self, ch: str) -> str:
        if self.supports(ch):
            return ch
        sub = SUBSTITUTES.get(ch)
        if sub is not None and all(self.supports(c) for c in sub):
            return sub
        return "?" if not ch.isspace() and ord(ch) < 0x10000 else ""

    def clean(self, value) -> str:
        """Text → safe Paragraph markup using only characters the font can draw."""
        text = _ASTRAL.sub("", "" if value is None else str(value))
        text = "".join(self._fit(ch) for ch in text)
        return escape(text).replace("\n", "<br/>")


class _Builder:
    def __init__(self, state: TripState) -> None:
        self.state = state
        self.fonts = _Fonts()
        self.story: list = []
        base = getSampleStyleSheet()
        f = self.fonts
        self.s = {
            "title": ParagraphStyle("t", parent=base["Title"], fontName=f.bold, fontSize=24, leading=30,
                                    textColor=ACCENT, alignment=TA_CENTER),
            "subtitle": ParagraphStyle("st", parent=base["Normal"], fontName=f.regular, fontSize=13, leading=18,
                                       textColor=MUTED, alignment=TA_CENTER),
            "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName=f.bold, fontSize=16, leading=20,
                                 textColor=ACCENT, spaceBefore=12, spaceAfter=6),
            "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName=f.bold, fontSize=12.5, leading=16,
                                 textColor=colors.black, spaceBefore=8, spaceAfter=3),
            "body": ParagraphStyle("b", parent=base["Normal"], fontName=f.regular, fontSize=9.5, leading=13,
                                   spaceAfter=3),
            "small": ParagraphStyle("sm", parent=base["Normal"], fontName=f.regular, fontSize=8, leading=10.5,
                                    textColor=MUTED),
            "cell": ParagraphStyle("c", parent=base["Normal"], fontName=f.regular, fontSize=8.5, leading=11),
            "cellb": ParagraphStyle("cb", parent=base["Normal"], fontName=f.bold, fontSize=8.5, leading=11,
                                    textColor=colors.white),
        }

    # -- primitives -------------------------------------------------------------------------------
    def p(self, text, style="body", markup: str = "") -> None:
        if text:
            self.story.append(Paragraph(markup or self.fonts.clean(text), self.s[style]))

    def h1(self, text) -> None:
        self.p(text, "h1")

    def h2(self, text) -> None:
        self.p(text, "h2")

    def labelled(self, label: str, text) -> None:
        if text:
            self.story.append(Paragraph(
                f"<font color='#1f6f5c'><b>{self.fonts.clean(label)}:</b></font> {self.fonts.clean(text)}", self.s["body"]
            ))

    def bullets(self, items, prefix: str = "•") -> None:
        for item in items or []:
            if item:
                self.story.append(Paragraph(f"{prefix} {self.fonts.clean(item)}", self.s["body"]))

    def link(self, url: str, text: str | None = None) -> str:
        return f'<link href="{escape(url, {chr(34): "&quot;"})}" color="#1f6f5c"><u>{self.fonts.clean(text or url)}</u></link>'

    def table(self, header: list[str], rows: list[list], widths: list[float], highlight_last: bool = False) -> None:
        data = [[Paragraph(self.fonts.clean(h), self.s["cellb"]) for h in header]]
        for row in rows:
            data.append([c if isinstance(c, Paragraph) else Paragraph(self.fonts.clean(c), self.s["cell"]) for c in row])
        t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1)
        style = [
            ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c9d6d3")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]
        if highlight_last:
            style.append(("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#d7ebe5")))
        t.setStyle(TableStyle(style))
        self.story += [t, Spacer(1, 4)]

    def box(self, lines: list[str], background, border) -> None:
        cells = [[Paragraph(line, self.s["body"])] for line in lines]
        t = Table(cells, colWidths=[174 * mm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), background),
            ("BOX", (0, 0), (-1, -1), 1, border),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
        ]))
        self.story += [t, Spacer(1, 6)]

    def unavailable(self, key: str) -> None:
        reasons = [e.split(":", 1)[1].strip() for e in self.state.get("errors") or [] if e.startswith(f"{key}:")]
        text = "This section is not available"
        self.p(f"{text}: {reasons[-1]}" if reasons else f"{text}.", "small")

    def money(self, value) -> str:
        cur = (self.state.get("trip") or {}).get("currency", "")
        try:
            return f"{float(value):,.0f} {cur}".strip()
        except (TypeError, ValueError):
            return ""

    # -- sections ---------------------------------------------------------------------------------
    def cover(self) -> None:
        trip, doc = self.state.get("trip") or {}, self.state.get("document") or {}
        self.story.append(Spacer(1, 30 * mm))
        self.p(doc.get("title") or f"Trip plan: {trip.get('destination', '')}", "title")
        self.p(doc.get("subtitle"), "subtitle")
        self.story.append(Spacer(1, 8 * mm))
        dates = (f"{trip.get('start_date')} to {trip.get('end_date')}" if trip.get("start_date")
                 else trip.get("travel_month") or "dates to be decided")
        meta = [
            f"{trip.get('destination', '')}, {trip.get('country', '')}",
            f"{dates} · {trip.get('duration_days')} days",
            f"{trip.get('travellers')} traveller(s) · {trip.get('traveller_profile') or ''} · {trip.get('budget_level')}",
        ]
        for line in meta:
            self.p(line, "subtitle")
        status = (self.state.get("news") or {}).get("overall_status")
        if status:
            self.story.append(Spacer(1, 6 * mm))
            self.p(f"Travel status: {status.replace('_', ' ')}", "subtitle")
        self.story.append(Spacer(1, 12 * mm))
        self.p(doc.get("executive_summary"))
        if doc.get("highlights"):
            self.h2("Highlights")
            self.bullets(doc["highlights"])
        self.alerts()
        self.story.append(PageBreak())

    def alerts(self) -> None:
        doc, news = self.state.get("document") or {}, self.state.get("news") or {}
        serious = [a for a in news.get("alerts") or [] if a.get("severity") in ("warning", "critical")]
        lines = [self.fonts.clean(a) for a in doc.get("key_alerts") or []]
        for a in serious:
            lines.append(f"<b>{self.fonts.clean(a.get('severity', '').upper())}</b> · {self.fonts.clean(a.get('title'))}"
                         f" — {self.fonts.clean(a.get('impact_on_trip'))}")
        if lines:
            self.h2("Key alerts")
            red = any(a.get("severity") == "critical" for a in serious) or bool(serious)
            self.box(lines, WARN_BG if red else CAUTION_BG, WARN if red else colors.orange)

    def best_time(self) -> None:
        self.h1("When to go")
        dest = self.state.get("destination") or {}
        if not dest:
            self.unavailable("destination")
        else:
            self.p(dest.get("overview"))
            self.labelled("Best time to visit", dest.get("best_time_summary"))
            self.labelled("Your dates", dest.get("travel_dates_assessment"))
            self.labelled("Best months", ", ".join(dest.get("best_months") or []))
            self.labelled("Months to avoid", ", ".join(dest.get("months_to_avoid") or []))
            self.labelled("Seasons", dest.get("seasonal_notes"))
        climate = self.state.get("climate") or []
        if climate:
            self.h2("Climate by month (last two years)")
            self.table(["Month", "High °C", "Low °C", "Rain mm", "Rainy days"],
                       [[r["month"], r["avg_high_c"], r["avg_low_c"], r["rain_mm"], r["rainy_days"]] for r in climate],
                       [30, 30, 30, 30, 30])

    def places(self) -> None:
        dest = self.state.get("destination") or {}
        self.h1("Places to visit")
        if not dest:
            self.unavailable("destination")
            return
        where = (self.state.get("trip") or {}).get("destination", "")
        for title, places in (("Top places", dest.get("top_places")), ("Hidden gems", dest.get("hidden_gems"))):
            if not places:
                continue
            self.h2(title)
            for pl in places:
                parts = [f"<b>{self.fonts.clean(pl.get('name'))}</b>"
                         f" <font color='#5f6b6a'>{self.fonts.clean(pl.get('category'))} · {self.fonts.clean(pl.get('area'))}</font>",
                         self.fonts.clean(pl.get("description"))]
                if pl.get("why_visit"):
                    parts.append(f"<i>Why:</i> {self.fonts.clean(pl['why_visit'])}")
                facts = " · ".join(x for x in (
                    pl.get("best_time_of_day") and f"Best: {pl['best_time_of_day']}",
                    pl.get("suggested_hours") and f"~{pl['suggested_hours']:g} h",
                    pl.get("entry_fee") and f"Entry: {pl['entry_fee']}",
                ) if x)
                if facts:
                    parts.append(self.fonts.clean(facts))
                if pl.get("tips"):
                    parts.append(f"<i>Tip:</i> {self.fonts.clean(pl['tips'])}")
                maps = f"https://www.google.com/maps/search/?api=1&query={quote_plus(f'{pl.get('name')}, {where}')}"
                parts.append(self.link(maps, "Open in maps"))
                self.story.append(KeepTogether([Paragraph("<br/>".join(parts), self.s["body"]), Spacer(1, 4)]))
        if dest.get("food_to_try"):
            self.h2("Food to try")
            self.bullets(dest["food_to_try"])
        if dest.get("local_experiences"):
            self.h2("Local experiences")
            self.bullets(dest["local_experiences"])
        if dest.get("etiquette_tips"):
            self.h2("Etiquette")
            self.bullets(dest["etiquette_tips"])

    def itinerary(self) -> None:
        self.story.append(PageBreak())
        self.h1("Day-by-day itinerary")
        it = self.state.get("itinerary") or {}
        if not it:
            self.unavailable("itinerary")
            return
        self.p(it.get("summary"))
        self.p(it.get("pace_notes"), "small")
        for day in it.get("days") or []:
            head = f"Day {day.get('day_number')}: {day.get('title', '')}"
            if day.get("date"):
                head += f" ({day['date']})"
            block = [Paragraph(self.fonts.clean(head), self.s["h2"])]
            meta = " · ".join(x for x in (day.get("area_focus"), day.get("weather_note")) if x)
            if meta:
                block.append(Paragraph(self.fonts.clean(meta), self.s["small"]))
            self.story.append(KeepTogether(block))
            rows = [[a.get("time_slot"),
                     Paragraph(f"<b>{self.fonts.clean(a.get('title'))}</b><br/>{self.fonts.clean(a.get('description'))}"
                               + (f"<br/><i>{self.fonts.clean(a.get('notes'))}</i>" if a.get("notes") else ""),
                               self.s["cell"]),
                     a.get("area"),
                     self.money(a.get("est_cost_per_person")) if a.get("est_cost_per_person") else "Free"]
                    for a in day.get("activities") or []]
            if rows:
                self.table(["When", "Activity", "Area", "Cost pp"], rows, [24, 96, 30, 24])
            self.labelled("Meals", "; ".join(day.get("meals") or []))
            self.labelled("Getting around", day.get("travel_notes"))
        if it.get("rainy_day_alternatives"):
            self.h2("Rainy-day alternatives")
            self.bullets(it["rainy_day_alternatives"])

    def stay(self) -> None:
        self.h1("Where to stay")
        stay = self.state.get("stay") or {}
        if not stay:
            self.unavailable("stay")
            return
        for area in stay.get("recommended_areas") or []:
            self.labelled(area.get("area", ""), f"{area.get('why', '')} Best for: {area.get('best_for', '')}".strip())
        options = stay.get("options") or []
        if options:
            self.table(["Name", "Area", "Type", "Per night", "Why"],
                       [[o.get("name"), o.get("area"), o.get("kind"),
                         o.get("price_range") or self.money(o.get("nightly_estimate")),
                         f"{o.get('why', '')} {o.get('booking_tip', '')}".strip()] for o in options],
                       [36, 26, 20, 26, 66])
        self.p(stay.get("booking_advice"))

    def budget(self) -> None:
        self.h1("Budget estimate")
        b = self.state.get("budget") or {}
        if not b:
            self.unavailable("budget")
            return
        cur = b.get("currency", "")
        fmt = lambda v: f"{float(v or 0):,.0f}"  # noqa: E731
        rows = [[line.get("category"), f"{line.get('description', '')} {line.get('notes', '')}".strip(),
                 f"{fmt(line.get('amount_low'))} - {fmt(line.get('amount_high'))}"] for line in b.get("lines") or []]
        rows.append(["Total", f"Per person: {fmt(b.get('per_person_low'))} - {fmt(b.get('per_person_high'))} {cur}",
                     f"{fmt(b.get('total_low'))} - {fmt(b.get('total_high'))}"])
        self.table(["Category", "Details", f"Range ({cur})"], rows, [32, 104, 38], highlight_last=True)
        self.p(b.get("fits_budget"))
        self.p(b.get("exchange_rate_note"), "small")
        if b.get("money_saving_tips"):
            self.h2("Money-saving tips")
            self.bullets(b["money_saving_tips"])

    def logistics(self) -> None:
        self.story.append(PageBreak())
        self.h1("Practical information")
        lg = self.state.get("logistics") or {}
        if not lg:
            self.unavailable("logistics")
            return
        for title, key in (("Getting there", "getting_there"), ("Getting around", "getting_around"),
                           ("Health and safety", "health_and_safety"), ("Emergency numbers", "emergency_numbers"),
                           ("Useful phrases", "language_tips")):
            if lg.get(key):
                self.h2(title)
                self.bullets(lg[key])
        for label, key in (("Visa and entry", "visa_and_entry"), ("Travel advisory", "travel_advisory"),
                           ("Money and payments", "money_and_payments"), ("Phone and internet", "connectivity"),
                           ("Power plugs", "power_plugs")):
            self.labelled(label, lg.get(key))

    def news(self) -> None:
        self.h1("News, alerts and events")
        news = self.state.get("news") or {}
        if not news:
            self.unavailable("news")
        else:
            self.labelled("Status", (news.get("overall_status") or "").replace("_", " "))
            self.p(news.get("status_summary"))
            self.labelled("Weather outlook", news.get("weather_outlook"))
            for title, items in (("Alerts", news.get("alerts")), ("Events during your trip", news.get("events_during_trip"))):
                if not items:
                    continue
                self.h2(title)
                for item in items:
                    text = (f"<b>{self.fonts.clean(item.get('title'))}</b> "
                            f"<font color='#5f6b6a'>({self.fonts.clean(item.get('severity'))}, "
                            f"{self.fonts.clean(item.get('date'))})</font><br/>{self.fonts.clean(item.get('summary'))}")
                    if item.get("impact_on_trip"):
                        text += f"<br/><i>For your trip:</i> {self.fonts.clean(item['impact_on_trip'])}"
                    if item.get("source_url"):
                        text += f"<br/>{self.link(item['source_url'], 'Source')}"
                    self.story.append(Paragraph(text, self.s["body"]))
        forecast = self.state.get("forecast") or []
        if forecast:
            self.h2("Weather forecast")
            self.table(["Date", "Conditions", "High °C", "Low °C", "Rain %", "Rain mm", "Wind km/h"],
                       [[r["date"], r["summary"], r["high_c"], r["low_c"], r["rain_chance_pct"], r["rain_mm"],
                         r["wind_kmh"]] for r in forecast],
                       [24, 34, 20, 20, 20, 20, 24])

    def packing(self) -> None:
        self.h1("Packing checklist")
        pk = self.state.get("packing") or {}
        if not pk:
            self.unavailable("packing")
            return
        box = self.fonts.clean("☐")
        for cat in pk.get("categories") or []:
            self.h2(cat.get("category"))
            self.bullets(cat.get("items"), prefix=box)
        self.p(pk.get("notes"), "small")

    def closing(self) -> None:
        doc = self.state.get("document") or {}
        if doc.get("before_you_go"):
            self.h1("Before you go")
            self.bullets(doc["before_you_go"], prefix=self.fonts.clean("☐"))
        self.p(doc.get("closing_note"))
        sources: list[str] = []
        for key in ("destination", "news", "logistics", "stay"):
            for url in (self.state.get(key) or {}).get("sources") or []:
                if url and url not in sources:
                    sources.append(url)
        if sources:
            self.h1("Sources")
            for url in sources:
                if url.startswith("http"):
                    self.story.append(Paragraph(self.link(url), self.s["small"]))
                else:
                    self.p(url, "small")

    def build(self, path: Path) -> Path:
        self.cover()
        self.best_time()
        self.places()
        self.itinerary()
        self.stay()
        self.budget()
        self.logistics()
        self.news()
        self.packing()
        self.closing()
        footer = f"Generated {date.today().isoformat()} · {DISCLAIMER}"
        font = self.fonts.regular
        footer_text = "".join(self.fonts._fit(ch) for ch in footer)

        def on_page(canvas, doc):
            canvas.saveState()
            canvas.setFont(font, 7.5)
            canvas.setFillColor(MUTED)
            canvas.drawString(18 * mm, 10 * mm, footer_text)
            canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
            canvas.restoreState()

        path.parent.mkdir(parents=True, exist_ok=True)
        title = (self.state.get("document") or {}).get("title") or "Trip plan"
        doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                                topMargin=16 * mm, bottomMargin=18 * mm, title=title, author="Trip Planner")
        doc.build(self.story, onFirstPage=on_page, onLaterPages=on_page)
        return path


def render_pdf(state: TripState, path: Path) -> Path:
    return _Builder(state).build(Path(path))
