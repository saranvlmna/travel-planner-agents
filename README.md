# Trip Planner

Describe a trip in plain words; a team of AI agents researches it and builds a complete trip-plan PDF.

Built with [LangGraph](https://langchain-ai.github.io/langgraph/) and Claude (`claude-opus-5-5` by default).

```
$ uv run trip-planner "4 days in Munnar next month for two, we love tea estates, waterfalls and local food"
→ Intake agent is reading your request...
✓ Intake agent done
✓ Facts (location, climate, forecast, currency) done
→ Destination, News and Logistics agents are researching in parallel...
  [destination] 🔎 web search: best time to visit Munnar
  [news] 🛠  tool: recent_news_tool(query=Munnar)
  ...
Draft plan for Munnar, India (2027-01-08 to 2027-01-11)
Press Enter to build the PDF, or describe what to change: make day 2 more relaxed
...
Your trip plan is ready: output/munnar-20261211-1702.pdf
```

## The agents

| Agent | Tools | What it does |
|---|---|---|
| Intake | – | Turns your description into structured trip details; asks if the destination or trip length is missing |
| Facts step (no AI) | Open-Meteo, Babel, Frankfurter | Location, two years of monthly climate, forecast (trips within 16 days), country currency/languages, exchange rate |
| Destination | Web search, Wikivoyage | Best time to visit, top places, hidden gems, food, experiences, etiquette |
| News | Web search, GDELT news, weather forecast | Recent alerts, safety/transport/health issues, events during the trip, weather outlook |
| Logistics | Web search, Wikivoyage | Getting there and around, visa/entry, advisories, money, SIM, plugs, emergency numbers |
| Itinerary | – | Day-by-day plan grouping nearby places, weather-aware, with rainy-day alternatives |
| Stay | Web search, Wikivoyage, exchange rate | Areas to stay and specific options in your budget |
| Packing | – | Packing list from weather, activities and customs |
| Budget | – | Cost ranges per category in your currency (totals computed in code) |
| PDF builder | – | Writes the summary, highlights, alerts and checklist; renders the PDF |

Destination, News and Logistics run in parallel, then Stay and Packing run in parallel.
Before the PDF is built you see a summary and can approve it or ask for changes; only the affected agents re-run.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
ant auth login          # or: cp .env.example .env and set ANTHROPIC_API_KEY
```

No other API keys are needed: web search is Claude's built-in tool, and the other data sources are free public APIs.

## Usage

```bash
uv run trip-planner                                  # asks you to describe the trip
uv run trip-planner "a week in Kyoto in April, solo, temples and food, budget 2000 USD"
uv run trip-planner "weekend in Coorg" --yes         # skip the review step
uv run trip-planner "..." --out ~/Trips --model claude-sonnet-5-5
```

PDFs are saved in `output/` by default.

**Cost:** one plan runs about 9 Claude calls plus four research agents that use web search, so each plan
costs noticeably more than a single chat message. Use `--model claude-sonnet-5-5` for a cheaper run.

**Tracing:** set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env` to see every agent step in LangSmith.

## Development

```bash
uv run pytest            # offline: no Claude calls, no network
```

Code map: `src/trip_planner/graph.py` (the graph), `agents/` (one file per agent), `tools/` (data sources),
`pdf/render.py` (PDF layout), `cli.py` (terminal app). Design: `docs/superpowers/specs/`.

## Limitations

- Plans are AI-generated: verify bookings, visas and advisories with official sources.
- The PDF can't shape complex scripts such as Malayalam or Devanagari (Latin and CJK render fine).
- GDELT news search is rate-limited; when it refuses, the News agent relies on web search.
