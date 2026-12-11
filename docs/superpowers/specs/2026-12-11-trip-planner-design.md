# Trip Planner — Design

## Intent

A person describes a trip in plain words in the terminal ("5 days in Munnar in March for two, we love tea estates and quiet places"). A team of LangGraph agents running on Claude researches it and produces one complete trip-plan PDF. The first phase is a terminal app for the owner; a web interface comes later.

## Goals

- One command turns a free-text trip description into a PDF plan.
- Agents (all on Claude via `langchain-anthropic`):
  1. **Intake**: turns free text into structured trip details; asks the user for anything critical that's missing.
  2. **Destination**: best time to visit, top places, hidden gems, food, local experiences, etiquette.
  3. **News**: recent news, weather alerts, safety/transport/health issues, events during the trip, weather outlook.
  4. **Logistics**: getting there, getting around, visa/entry, advisories, money, connectivity, plugs, emergency numbers.
  5. **Itinerary**: day-by-day plan grouping nearby places, with weather-aware notes and rainy-day alternatives.
  6. **Stay**: recommended areas and stay options that fit the budget and itinerary.
  7. **Packing**: packing list from climate/forecast and planned activities.
  8. **Budget**: cost estimate per category in the user's currency.
  9. **PDF builder**: writes the summary/highlights/alerts and renders the full PDF.
- Human review before the PDF: the user approves, or types changes ("swap day 3 for a beach day"); only the affected agents and those downstream re-run.
- Progress is visible in the terminal while agents work.

## Non-goals (this phase)

- Web UI / API, user accounts, saved plan history.
- Booking anything, live prices, or real-time availability.
- Maps or photos embedded in the PDF (clickable map links only).
- Translating the PDF into non-Latin scripts.

## Anti-goals

- A PDF that looks complete but is built on invented facts: research agents must use tools and list sources; deterministic numbers (climate, forecast, exchange rates, budget totals) come from code, not the model.
- One failing agent or free API breaking the whole run: research and extras sections degrade to a "not available" note.

## Constraints

- Python ≥ 3.12, managed by `uv`. LangGraph 1.3.x, `langchain-anthropic` 1.9.x.
- Model: `claude-opus-5-5` (override with env `TRIP_PLANNER_MODEL`). Adaptive thinking; effort set explicitly (Opus 5.5 defaults to `medium`). Forced `tool_choice` is rejected by Opus 5.5, so structured output uses `method="json_schema"` (native structured outputs). Server-side refusal fallbacks are on (`server-side-fallback-2026-07-01`, `fallbacks: "default"`). Never send `temperature`.
- Credentials: `ant auth login` or `ANTHROPIC_API_KEY` in `.env`. No other paid keys required.
- Web research uses Claude's server-side web search tool (`web_search_20260318`).
- Free, keyless data sources: Open-Meteo (geocoding, forecast, historical archive), Wikivoyage API, GDELT DOC 2.0, Babel CLDR data (offline; REST Countries v5 now needs a key), Frankfurter (fallback open.er-api.com). Requests send a generic User-Agent with no personal details.

## Approaches considered

1. **Fixed LangGraph workflow with agent subgraphs (chosen).** A main graph with fixed stages and parallel fan-out; agents that need tools are their own compiled LangGraph subgraphs (model ↔ tools loop). Predictable order, parallel research, easy partial re-runs, cheap to reason about.
2. **Supervisor agent routing workers.** A Claude supervisor decides which agent runs next. More flexible, but slower, costlier, and less predictable for a pipeline whose order is already known.
3. **Single agent with all tools.** Least code, but one huge context, no parallelism, and no clean place to re-run just the itinerary.

The user handed over the "how"; approach 1 is the pick.

## Architecture

```
intake ──(missing info)──> clarify (interrupt) ──> intake
   │
   ▼
facts (geocode, climate, forecast, country, exchange — no LLM)
   │
   ├──> destination ─┐
   ├──> news ────────┼──> itinerary ──┬──> stay ────┐
   └──> logistics ───┘                └──> packing ─┴──> budget ──> review (interrupt)
                                                                     │  approve → pdf → END
                                                                     └─ changes → revise ──> earliest affected stage
```

- Stages for revision: `research` (destination/news/logistics, only the chosen ones) → `itinerary` → `extras` (stay/packing, only the chosen ones) → `budget` → `pdf`. Downstream stages re-run via graph edges.
- Fan-in uses one edge per upstream node (not a list join) so a partial re-run still triggers the next stage.
- State holds plain dicts (`model_dump()`), not Pydantic objects, so the checkpointer serializes cleanly.
- Research agents: research loop (Claude + web search + custom tools) produces notes, then a separate structured-output call extracts the schema. Web search and structured output aren't combined in one call.
- Revisions: every agent prompt gets the accumulated user change requests and, when it exists, its own previous output so changes are minimal.
- The PDF builder: Claude writes the narrative parts (title, executive summary, highlights, key alerts, before-you-go checklist); ReportLab renders everything deterministically to `output/<destination-slug>-<YYYYMMDD-HHMM>.pdf`.

## Decided values

| Setting | Value |
|---|---|
| Research agent effort | `medium` |
| Extraction / routing effort | `low` |
| Itinerary, budget, document effort | `medium` |
| `max_tokens` | 16000 |
| Web search `max_uses` per agent | 6 |
| Max model turns per research agent | 12 |
| Max clarify rounds | 2 (then defaults: 3 days) |
| Forecast window | trip dates within 16 days of today |
| Climate history | last 2 full calendar years, monthly averages |
| GDELT | last 14 days, 20 articles |
| Wikivoyage text cap | 12000 characters |

## Left to the builder

Prompt wording, PDF styling, terminal formatting, exact tool descriptions.
