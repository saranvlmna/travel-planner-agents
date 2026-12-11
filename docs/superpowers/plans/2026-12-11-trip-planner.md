# Trip Planner Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A terminal app where a user describes a trip and a team of LangGraph agents on Claude researches it and produces a full trip-plan PDF.

**Architecture:** One main LangGraph `StateGraph` with fixed stages: intake → facts → parallel research (destination, news, logistics) → itinerary → parallel extras (stay, packing) → budget → human review → PDF. Research agents are their own compiled subgraphs (model ↔ tools loop with Claude's server-side web search plus keyless public APIs), followed by a structured-output extraction. Deterministic numbers (climate, forecast, exchange rate, budget totals) come from code.

**Tech Stack:** Python 3.12 (uv), LangGraph 1.3.2, langchain-anthropic 1.9.0 (anthropic 2.20.0), Pydantic 2, httpx, ReportLab, rich, python-dotenv; pytest + respx for tests.

**Spec:** `docs/superpowers/specs/2026-12-11-trip-planner-design.md`

## Global Constraints

- Python `>=3.12`; run everything through `uv run`.
- Default model `claude-opus-5-5`; env `TRIP_PLANNER_MODEL` overrides.
- Never pass `temperature`, `thinking={"type":"disabled"}`, or `budget_tokens`. Set `effort` explicitly on every model.
- Never force `tool_choice`; structured output only via `with_structured_output(Schema, method="json_schema")`.
- Refusal fallbacks on: `betas=["server-side-fallback-2026-07-01"]`, `model_kwargs={"fallbacks": "default"}`.
- Web search tool spec: `{"type": "web_search_20260318", "name": "web_search", "max_uses": 6}`.
- Every HTTP call: `httpx`, timeout 20 s, header `User-Agent: trip-planner/0.1 (personal travel planning tool)`. No personal data in requests.
- Tools never raise to the agent: on failure they return `{"error": "<message>"}`.
- Graph state stores plain dicts (`Model.model_dump()`), never Pydantic instances.
- Effort: research `medium`, extraction/routing `low`, itinerary/budget/document `medium`. `max_tokens=16000`.
- Limits: research agent 12 model turns; clarify 2 rounds then default `duration_days=3`; forecast only when trip start is within 16 days; climate = last 2 full calendar years; GDELT 14 days / 20 records; Wikivoyage text ≤ 12000 chars.
- Tests never call the Anthropic API or the network: HTTP via `respx`, LLM via monkeypatching `trip_planner.llm.structured` and `trip_planner.agents.research.run_research_agent`.

## Review Focus

1. **Ambiguous or unknown destination** (e.g. "Coorg", a typo): geocoding returns nothing → the run continues without coordinates; climate/forecast sections say "not available"; agents still research by name. *Test: Task 3 `test_geocode_not_found_returns_error`, Task 9 `test_facts_without_location`.*
2. **Trip dates far in the future, or no dates at all:** no forecast is fetched and the plan says the forecast will be available closer to the date; with no dates, the destination agent's best months drive the plan. *Test: Task 9 `test_facts_skips_forecast_outside_window`.*
3. **A free API is down or rate-limited (GDELT 429, Wikivoyage 500):** the tool returns `{"error": ...}`; the agent carries on with web search. *Test: Task 3 `test_gdelt_rate_limited_returns_error`.*
4. **Non-Latin text in place names or descriptions** (Japanese, Malayalam, emoji): the PDF renders without crashing; it uses a system Unicode TTF when found, otherwise unsupported characters are replaced. *Test: Task 11 `test_render_handles_non_latin_text`.*
5. **A research agent fails (exception, refusal):** its section becomes "not available" with the error in `state["errors"]`; the PDF still builds. Authentication errors stop the run with a clear message. *Test: Task 7 `test_soft_fail_records_error`, Task 12 `test_graph_survives_failed_news_agent`.*

---

## File Structure

```
src/trip_planner/
  __init__.py          main() → cli.main
  cli.py               terminal entry: args, streaming progress, interrupts
  config.py            env loading, model name, constants from Global Constraints
  llm.py               get_llm(), structured(), refusal check
  schemas.py           all Pydantic output models
  state.py             TripState TypedDict + load()/dump() helpers
  prompts.py           shared prompt pieces (today's date, revision block)
  graph.py             build_graph() wiring + routing functions
  tools/
    http.py            get_json() shared client
    geo.py             geocode()
    weather.py         climate_by_month(), forecast()
    guide.py           travel_guide()  (Wikivoyage)
    news.py            recent_news()   (GDELT)
    country.py         country_info()
    currency.py        exchange_rate()
    langchain_tools.py @tool wrappers + WEB_SEARCH spec
  agents/
    research.py        build_research_subgraph(), run_research_agent()
    nodes_util.py      soft_fail decorator, revision_context()
    intake.py          intake_node, clarify_node
    facts.py           facts_node
    destination.py     destination_node
    news.py            news_node
    logistics.py       logistics_node
    itinerary.py       itinerary_node
    stay.py            stay_node
    packing.py         packing_node
    budget.py          budget_node, compute_totals()
    review.py          review_node, revise_node, route_after_review(), route_revision()
    pdf_builder.py     pdf_node
  pdf/
    render.py          render_pdf()
tests/
  conftest.py          sample state fixtures, fake LLM fixtures
  test_schemas.py  test_llm.py  test_tools.py  test_research.py
  test_intake.py  test_facts.py  test_agents.py  test_budget.py
  test_review.py  test_render.py  test_graph.py  test_cli.py
.env.example  .gitignore  README.md
```

---

### Task 1: Project setup, config, schemas, state helpers

The uv project and dependencies already exist (`pyproject.toml`, `uv.lock`, `src/trip_planner/__init__.py`).

**Files:**
- Create: `.gitignore` (`.env`, `.venv/`, `output/`, `__pycache__/`, `.pytest_cache/`), `.env.example`, `src/trip_planner/config.py`, `src/trip_planner/schemas.py`, `src/trip_planner/state.py`
- Modify: `pyproject.toml` (description; `[tool.pytest.ini_options] testpaths=["tests"]`)
- Test: `tests/test_schemas.py`

**Interfaces:**
- Produces:
  - `config.MODEL: str`, `config.FALLBACK_BETA = "server-side-fallback-2026-07-01"`, `config.MAX_TOKENS = 16000`, `config.HTTP_TIMEOUT = 20.0`, `config.USER_AGENT`, `config.FORECAST_WINDOW_DAYS = 16`, `config.MAX_CLARIFY_ROUNDS = 2`, `config.DEFAULT_DURATION_DAYS = 3`, `config.RESEARCH_MAX_TURNS = 12`, `config.WEB_SEARCH_MAX_USES = 6`, `config.OUTPUT_DIR = Path("output")`, `config.load_env() -> None` (loads `.env` via python-dotenv).
  - `schemas.py` models (all fields required unless noted; use `""` / `0` / `[]` for "unknown" — no `Optional`, to keep structured-output schemas simple):
    - `TripRequest`: `destination: str, country: str, origin: str, nationality: str, start_date: str` (ISO or ""), `end_date: str, duration_days: int, travel_month: str, travellers: int, traveller_profile: str, budget_level: Literal["budget","mid-range","luxury"], budget_amount: float, currency: str` (ISO 4217, default "USD"), `interests: list[str], pace: Literal["relaxed","moderate","packed"], special_requirements: str, missing_info: list[str]`
    - `Place`: `name, category, description, why_visit, area, best_time_of_day, entry_fee, tips: str; suggested_hours: float`
    - `DestinationReport`: `overview, best_time_summary, travel_dates_assessment, seasonal_notes: str; best_months, months_to_avoid, food_to_try, local_experiences, etiquette_tips, sources: list[str]; top_places, hidden_gems: list[Place]`
    - `NewsItem`: `title, summary, date, source_url, impact_on_trip: str; category: Literal["weather","safety","transport","health","event","political","other"]; severity: Literal["info","advisory","warning","critical"]`
    - `NewsReport`: `overall_status: Literal["all_clear","caution","reconsider"]; status_summary, weather_outlook: str; alerts, events_during_trip: list[NewsItem]; sources: list[str]`
    - `LogisticsReport`: `getting_there, getting_around, health_and_safety, emergency_numbers, language_tips, sources: list[str]; visa_and_entry, travel_advisory, money_and_payments, connectivity, power_plugs: str`
    - `Activity`: `time_slot, title, description, place_name, area, notes: str; duration_hours, est_cost_per_person: float`
    - `DayPlan`: `day_number: int; date, title, area_focus, weather_note, travel_notes: str; activities: list[Activity]; meals: list[str]`
    - `Itinerary`: `summary, pace_notes: str; days: list[DayPlan]; rainy_day_alternatives: list[str]`
    - `StayArea`: `area, why, best_for: str`; `StayOption`: `name, area, kind, price_range, why, booking_tip: str; nightly_estimate: float`; `StayReport`: `recommended_areas: list[StayArea]; options: list[StayOption]; booking_advice: str; sources: list[str]`
    - `PackingCategory`: `category: str; items: list[str]`; `PackingList`: `categories: list[PackingCategory]; notes: str`
    - `BudgetLine`: `category, description, notes: str; amount_low, amount_high: float`; `BudgetReport`: `currency: str; lines: list[BudgetLine]; total_low, total_high, per_person_low, per_person_high: float` (code-computed); `exchange_rate_note, fits_budget: str; money_saving_tips: list[str]`
    - `TripDocument`: `title, subtitle, executive_summary, closing_note: str; highlights, key_alerts, before_you_go: list[str]`
    - `RevisionPlan`: `agents: list[Literal["destination","news","logistics","itinerary","stay","packing","budget","pdf"]]; instructions: str`
  - `state.TripState(TypedDict, total=False)`: `user_request: str, clarifications: list[str], clarify_rounds: int, trip: dict, location: dict, climate: list[dict], forecast: list[dict], country: dict, exchange: dict, destination: dict, news: dict, logistics: dict, itinerary: dict, stay: dict, packing: dict, budget: dict, document: dict, feedback: Annotated[list[str], operator.add], revision: dict, approved: bool, pdf_path: str, errors: Annotated[list[str], operator.add]`
  - `state.load(state: TripState, key: str, model: type[T]) -> T | None`; `state.dump(obj: BaseModel) -> dict`

- [ ] **Step 1: Write failing tests** in `tests/test_schemas.py`:
  - `test_trip_request_roundtrip`: `TripRequest.model_validate(sample)` then `dump()` equals `sample` (sample: Munnar, India, 5 days, 2 travellers, `"mid-range"`, `"INR"`).
  - `test_load_returns_none_for_missing_key`: `load({}, "news", NewsReport) is None`.
  - `test_load_rebuilds_model`: `load({"packing": {"categories": [{"category": "Clothes", "items": ["Rain jacket"]}], "notes": ""}}, "packing", PackingList).categories[0].items == ["Rain jacket"]`.
  - `test_feedback_reducer_appends`: `TripState.__annotations__["feedback"]` metadata contains `operator.add`.
- [ ] **Step 2:** `uv run pytest tests/test_schemas.py -v` → FAIL (ImportError).
- [ ] **Step 3:** Implement `config.py`, `schemas.py`, `state.py` per Interfaces. `.env.example` lists `ANTHROPIC_API_KEY=`, `TRIP_PLANNER_MODEL=claude-opus-5-5`, optional `LANGSMITH_TRACING=false`, `LANGSMITH_API_KEY=`.
- [ ] **Step 4:** `uv run pytest tests/test_schemas.py -v` → 4 passed.
- [ ] **Step 5: Commit** (`git init` first — the folder isn't a repo yet):
```bash
git init && git add -A && git commit -m "feat: project setup, schemas and state"
```

---

### Task 2: LLM layer

**Files:**
- Create: `src/trip_planner/llm.py`, `src/trip_planner/prompts.py`
- Test: `tests/test_llm.py`

**Interfaces:**
- Consumes: `config.*`
- Produces:
  - `class TripPlannerError(Exception)` (in `llm.py`) — user-facing failure.
  - `get_llm(effort: Literal["low","medium","high"] = "medium") -> ChatAnthropic` — `model=config.MODEL, max_tokens=config.MAX_TOKENS, effort=effort, max_retries=3, timeout=600`, plus the fallback beta/model_kwargs (Global Constraints).
  - `check_refusal(message: AIMessage) -> None` — raises `TripPlannerError` when `message.response_metadata.get("stop_reason") == "refusal"`, including `stop_details` category if present.
  - `structured(schema: type[T], system: str, prompt: str, effort: str = "low") -> T` — `get_llm(effort).with_structured_output(schema, method="json_schema", include_raw=True)`; refusal or parse failure → `TripPlannerError`.
  - `prompts.today() -> str` (ISO date), `prompts.trip_context(trip: dict) -> str` (readable block of the trip details), `prompts.revision_block(feedback: list[str], previous: dict | None) -> str` ("" when no feedback).

- [ ] **Step 1: Write failing tests** (no network — inspect the request payload):
  - `test_payload_has_effort_and_fallbacks`: `p = get_llm("low")._get_request_payload([HumanMessage("hi")])`; assert `p["output_config"]["effort"] == "low"`, `p["fallbacks"] == "default"`, `"server-side-fallback-2026-07-01" in p["betas"]`, `"temperature" not in p`, `p["model"] == "claude-opus-5-5"`.
  - `test_model_env_override`: with `monkeypatch.setenv("TRIP_PLANNER_MODEL", "claude-sonnet-5-5")` and `importlib.reload(config)`, payload model is `"claude-sonnet-5-5"`.
  - `test_check_refusal_raises`: `AIMessage("", response_metadata={"stop_reason": "refusal"})` → `TripPlannerError`.
  - `test_revision_block_empty_without_feedback`: `revision_block([], {"a": 1}) == ""`; with feedback it contains the feedback text and `"Previous version"`.
- [ ] **Step 2:** `uv run pytest tests/test_llm.py -v` → FAIL.
- [ ] **Step 3:** Implement `llm.py` and `prompts.py`. `get_llm` reads `config.MODEL` at call time (not import time) so the override test works.
- [ ] **Step 4:** `uv run pytest tests/test_llm.py -v` → 4 passed.
- [ ] **Step 5: Commit** `feat: Claude model factory and structured output helper`

---

### Task 3: Data tools (keyless public APIs)

**Files:**
- Create: `src/trip_planner/tools/{__init__,http,geo,weather,guide,news,country,currency}.py`
- Test: `tests/test_tools.py` (respx)

**Interfaces:**
- Produces (all sync, return dicts/lists, `{"error": str}` on any failure):
  - `http.get_json(url: str, params: dict | None = None) -> dict | list` — raises `httpx.HTTPError`; callers catch.
  - `geo.geocode(place: str, country: str = "") -> dict` → `{name, latitude, longitude, country, country_code, admin1, timezone}`. Open-Meteo `https://geocoding-api.open-meteo.com/v1/search?name=…&count=5&language=en`. Try the full string, then the first comma-separated part; prefer a result whose `country` matches `country` (case-insensitive). None found → `{"error": "Location not found: <place>"}`.
  - `weather.climate_by_month(lat: float, lon: float, today: date) -> list[dict]` → 12 rows `{month: "Jan", avg_high_c, avg_low_c, rain_mm, rainy_days}` (one decimal) from `https://archive-api.open-meteo.com/v1/archive` daily `temperature_2m_max,temperature_2m_min,precipitation_sum`, the two full calendar years before `today`. `rain_mm` = average monthly total; `rainy_days` = average count of days with ≥ 1 mm.
  - `weather.forecast(lat: float, lon: float, start: date, end: date) -> list[dict]` → `{date, summary, high_c, low_c, rain_chance_pct, rain_mm, wind_kmh}` from `https://api.open-meteo.com/v1/forecast` daily `weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum,wind_speed_10m_max`, `timezone=auto`. `summary` from a WMO code map (0 Clear, 1–3 Partly cloudy, 45/48 Fog, 51–57 Drizzle, 61–67 Rain, 71–77 Snow, 80–82 Rain showers, 95–99 Thunderstorm).
  - `guide.travel_guide(place: str, sections: list[str] | None = None) -> dict` → `{title, url, sections: {name: text}}`. Wikivoyage `https://en.wikivoyage.org/w/api.php` `action=query&prop=extracts&explaintext=1&exsectionformat=wiki&redirects=1&format=json&titles=<place>`; split on `== Heading ==` lines; default sections `["Understand","Climate","Get in","Get around","See","Do","Eat","Stay safe"]`; total text ≤ 12000 chars. Missing page → error.
  - `news.recent_news(query: str, days: int = 14, limit: int = 20) -> list[dict] | dict` → `[{title, url, domain, published}]` from `https://api.gdeltproject.org/api/v2/doc/doc` `mode=artlist&format=json&sort=datedesc&timespan=<days>d&maxrecords=<limit>&query="<query>" sourcelang:english`. Non-200 or non-JSON body → error dict.
  - `country.country_info(name: str) -> dict` → `{name, capital, region, currencies: [{code, name, symbol}], languages: [str], timezones, calling_code, driving_side}` from `https://restcountries.com/v3.1/name/<name>?fullText=true` (retry without `fullText` on 404).
  - `currency.exchange_rate(base: str, target: str) -> dict` → `{base, target, rate, date, source}`; same currency → rate 1.0 without a request; Frankfurter `https://api.frankfurter.app/latest?from=&to=`, fallback `https://open.er-api.com/v6/latest/<base>`.

- [ ] **Step 1: Write failing tests** (respx-mocked JSON fixtures, one per tool):
  - `test_geocode_prefers_matching_country`: two results (Munnar/India, Munnar/Other) with `country="India"` → `country_code == "IN"`.
  - `test_geocode_falls_back_to_first_part`: first call `"Munnar, Kerala"` returns `{}`, second `"Munnar"` returns a result → found.
  - `test_geocode_not_found_returns_error`: both empty → `"error" in result`.
  - `test_climate_by_month_averages`: synthetic 2 years where every January day is 30/20 °C with 2 mm rain → Jan row `avg_high_c == 30.0`, `rainy_days == 31.0`, `rain_mm == 62.0`; 12 rows.
  - `test_forecast_maps_weather_codes`: code 63 → `"Rain"`, 95 → `"Thunderstorm"`.
  - `test_travel_guide_splits_sections`: extract `"intro\n== See ==\nTea museum\n== Eat ==\nAppam"` → `sections["See"] == "Tea museum"`; section text capped (12001-char See → total ≤ 12000).
  - `test_gdelt_rate_limited_returns_error`: 429 → `"error" in result`.
  - `test_exchange_rate_same_currency_no_request`: `exchange_rate("INR","INR")["rate"] == 1.0` with respx asserting no calls.
  - `test_exchange_rate_falls_back`: Frankfurter 404 → er-api `{"rates": {"USD": 0.012}}` → `rate == 0.012`, `source == "open.er-api.com"`.
  - `test_country_info_parses`: India fixture → `currencies[0]["code"] == "INR"`, `driving_side == "left"`.
- [ ] **Step 2:** `uv run pytest tests/test_tools.py -v` → FAIL.
- [ ] **Step 3:** Implement each tool module per Interfaces; one shared `httpx.Client` in `http.py` with `config.HTTP_TIMEOUT` and `config.USER_AGENT`.
- [ ] **Step 4:** `uv run pytest tests/test_tools.py -v` → 10 passed.
- [ ] **Step 5: Commit** `feat: keyless data tools (weather, guide, news, country, currency)`

---

### Task 4: LangChain tool wrappers

**Files:**
- Create: `src/trip_planner/tools/langchain_tools.py`
- Test: append to `tests/test_tools.py`

**Interfaces:**
- Consumes: Task 3 functions.
- Produces:
  - `WEB_SEARCH: dict` (the spec in Global Constraints).
  - `@tool` functions with descriptions that say *when* to call them: `travel_guide_tool(place: str, sections: list[str] | None = None) -> str`, `recent_news_tool(query: str, days: int = 14) -> str`, `weather_forecast_tool(latitude: float, longitude: float, start_date: str, end_date: str) -> str` (refuses dates outside the 16-day window with an error string), `exchange_rate_tool(base: str, target: str) -> str`. Each returns `json.dumps(result)`.
  - Tool sets: `DESTINATION_TOOLS = [travel_guide_tool]`, `NEWS_TOOLS = [recent_news_tool, weather_forecast_tool]`, `LOGISTICS_TOOLS = [travel_guide_tool]`, `STAY_TOOLS = [travel_guide_tool, exchange_rate_tool]`.

- [ ] **Step 1: Failing test** `test_tool_wrappers_return_json`: monkeypatch `guide.travel_guide` to return `{"title": "Munnar"}`; `json.loads(travel_guide_tool.invoke({"place": "Munnar"}))["title"] == "Munnar"`; `weather_forecast_tool` with a start date 40 days ahead returns a string containing `"error"`.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** run → PASS.
- [ ] **Step 5: Commit** `feat: LangChain tool wrappers and web search spec`

---

### Task 5: Research agent subgraph

**Files:**
- Create: `src/trip_planner/agents/{__init__,research}.py`
- Test: `tests/test_research.py`

**Interfaces:**
- Consumes: `llm.get_llm`, `llm.check_refusal`, `config.RESEARCH_MAX_TURNS`, tool sets.
- Produces:
  - `build_research_subgraph(model: BaseChatModel, tools: list[BaseTool], name: str) -> CompiledStateGraph` over `MessagesState`: node `model` → if last AI message has `tool_calls` → node `tools` (`ToolNode(tools, handle_tool_errors=True)`) → `model`; if `stop_reason == "pause_turn"` → `model`; else END. Each `model` call emits a progress event via `get_stream_writer()`: `{"agent": name, "event": "web_search", "detail": <query>}` for each `server_tool_use` block, `{"agent": name, "event": "tool", "detail": "<tool>(<args summary>)"}` for each tool call.
  - `run_research_agent(name: str, system: str, task: str, tools: list[BaseTool], effort: str = "medium") -> str` — binds `tools + [WEB_SEARCH]`, invokes with `recursion_limit = 2 * RESEARCH_MAX_TURNS + 1`, calls `check_refusal` on the final message, returns the final text (concatenated text blocks). The system prompt it builds appends: "Use tools before answering; finish with detailed notes and a 'Sources:' list of URLs."
  - `research_and_extract(name: str, schema: type[T], system: str, task: str, tools: list[BaseTool]) -> T` — `run_research_agent(...)` then `llm.structured(schema, <extraction system>, <task + notes>, effort="low")`.

- [ ] **Step 1: Failing tests** using `langchain_core.language_models.fake_chat_models.GenericFakeChatModel` (wrap it so `bind_tools` returns itself):
  - `test_subgraph_runs_tool_then_finishes`: fake responses `[AIMessage("", tool_calls=[{"name": "echo", "args": {"x": "hi"}, "id": "1"}]), AIMessage("done")]`, tool `echo` records calls → tool called once with `"hi"`, final message content `"done"`.
  - `test_subgraph_continues_on_pause_turn`: first `AIMessage("partial", response_metadata={"stop_reason": "pause_turn"})`, then `AIMessage("final")` → final `"final"`, model invoked twice.
  - `test_research_and_extract_uses_structured`: monkeypatch `run_research_agent` → `"notes"` and `llm.structured` → `PackingList(categories=[], notes="x")`; returns that object and `structured` received a prompt containing `"notes"`.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement (inject the model into `build_research_subgraph` so tests pass a fake; `run_research_agent` builds the real one). **Step 4:** run → 3 passed.
- [ ] **Step 5: Commit** `feat: research agent subgraph with web search and progress events`

---

### Task 6: Intake and clarify nodes

**Files:**
- Create: `src/trip_planner/agents/intake.py`
- Test: `tests/test_intake.py`

**Interfaces:**
- Consumes: `llm.structured`, `prompts.today`, `TripRequest`.
- Produces:
  - `intake_node(state: TripState) -> dict` → `{"trip": dump(TripRequest)}`. Prompt includes today's date, `user_request`, and all `clarifications`; resolves relative dates ("next March"); fills `duration_days` from dates when both given; puts questions for missing **destination** or **trip length** (no dates and no duration) in `missing_info`, nothing else. After `MAX_CLARIFY_ROUNDS`, clears `missing_info` and sets `duration_days = DEFAULT_DURATION_DAYS` if still 0.
  - `route_after_intake(state) -> Literal["clarify", "facts"]` — `"clarify"` when `trip.missing_info` is non-empty and `clarify_rounds < MAX_CLARIFY_ROUNDS`.
  - `clarify_node(state) -> dict` — `answer = interrupt({"type": "clarify", "questions": trip["missing_info"]})`; returns `{"clarifications": state["clarifications"] + [answer], "clarify_rounds": rounds + 1}`.

- [ ] **Step 1: Failing tests** (monkeypatch `structured`):
  - `test_route_to_clarify_when_missing`: `missing_info=["How many days?"]`, rounds 0 → `"clarify"`; rounds 2 → `"facts"`.
  - `test_intake_defaults_duration_after_max_rounds`: structured returns `duration_days=0, missing_info=["How long?"]`, `clarify_rounds=2` → result trip `duration_days == 3` and `missing_info == []`.
  - `test_clarify_appends_answer`: run a tiny graph (`clarify` only, `InMemorySaver`), resume with `Command(resume="5 days")` → `clarifications == ["5 days"]`, `clarify_rounds == 1`.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** run → PASS.
- [ ] **Step 5: Commit** `feat: intake agent with clarification interrupt`

---

### Task 7: Shared node utilities and facts node

**Files:**
- Create: `src/trip_planner/agents/nodes_util.py`, `src/trip_planner/agents/facts.py`
- Test: `tests/test_facts.py`, `tests/test_agents.py` (soft-fail part)

**Interfaces:**
- Produces:
  - `soft_fail(key: str)` decorator for node functions: on any exception except `anthropic.AuthenticationError`, `anthropic.PermissionDeniedError`, and `GraphInterrupt`, returns `{key: {}, "errors": [f"{key}: {exc}"]}`.
  - `revision_context(state: TripState, key: str) -> str` — `prompts.revision_block(state.get("feedback", []), state.get(key))`, plus `state["revision"]["instructions"]` when present.
  - `facts_node(state) -> dict` → `location` (geocode of `trip.destination`, `trip.country`), `climate` (needs location), `forecast` (only if `start_date` parses and `0 <= (start - today).days <= 16`; end capped at today+16), `country`, `exchange` (local currency from `country.currencies[0].code` → `trip.currency`). Any part that fails is `{}`/`[]` and adds a line to `errors`. Network calls run concurrently (`ThreadPoolExecutor`).

- [ ] **Step 1: Failing tests** (monkeypatch the tool functions inside `facts`):
  - `test_facts_without_location`: geocode returns `{"error": ...}` → `location == {}`, `climate == []`, `forecast == []`, `errors` has one geocode line, country still filled.
  - `test_facts_skips_forecast_outside_window`: start date today+40 → forecast not called, `forecast == []`.
  - `test_facts_fetches_forecast_inside_window`: start today+3, end today+20 → forecast called with end == today+16.
  - `test_soft_fail_records_error`: a decorated node raising `RuntimeError("boom")` → `{"news": {}, "errors": ["news: boom"]}`; raising `anthropic.AuthenticationError` re-raises.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** run → PASS.
- [ ] **Step 5: Commit** `feat: facts node and node utilities`

---

### Task 8: Research agents — destination, news, logistics

**Files:**
- Create: `src/trip_planner/agents/{destination,news,logistics}.py`
- Test: `tests/test_agents.py`

**Interfaces:**
- Consumes: `research_and_extract`, tool sets, `soft_fail`, `revision_context`, `prompts.trip_context`.
- Produces: `destination_node`, `news_node`, `logistics_node` — each `(state: TripState) -> dict` returning `{"destination"|"news"|"logistics": dict}`, decorated with `soft_fail`.
  - Destination task includes: trip context, climate table (from `state["climate"]`), lat/lon; asks for best time, assessment of the chosen dates (or recommended month if none), 8–12 top places, 3–5 hidden gems, food, experiences, etiquette. Places carry an `area` so the itinerary can group them.
  - News task includes: today's date, trip dates, forecast rows, and instructs: weather alerts, natural hazards, strikes/protests, transport disruptions, health advisories, closures, festivals/events in the trip window; only items from the last ~30 days or scheduled for the trip window; each with a source URL.
  - Logistics task includes: origin, nationality (or "unknown — give general guidance"), country facts from `state["country"]`; asks for getting there, getting around, visa/entry, official advisory, health, money, connectivity, plugs, emergency numbers.

- [ ] **Step 1: Failing tests** (monkeypatch `research_and_extract` to capture `task` and return a minimal valid model):
  - `test_destination_task_includes_climate_and_interests`: task text contains `"Jan"` row values and `"tea"`.
  - `test_news_task_includes_today_and_forecast`: contains today's ISO date and a forecast summary.
  - `test_logistics_unknown_nationality_note`: nationality `""` → task contains `"unknown"`.
  - `test_agent_revision_includes_previous_output`: state with `feedback=["more food places"]` and existing `destination` → task contains `"more food places"` and `"Previous version"`.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** run → PASS.
- [ ] **Step 5: Commit** `feat: destination, news and logistics agents`

---

### Task 9: Planning agents — itinerary, stay, packing, budget

**Files:**
- Create: `src/trip_planner/agents/{itinerary,stay,packing,budget}.py`
- Test: `tests/test_agents.py`, `tests/test_budget.py`

**Interfaces:**
- Consumes: `llm.structured`, `research_and_extract`, state keys from Task 7–8.
- Produces:
  - `itinerary_node(state) -> {"itinerary": dict}` — `structured(Itinerary, …, effort="medium")`, no tools; exactly `trip.duration_days` days; groups places by `area`; uses forecast/climate for `weather_note`; respects `pace`; costs per person in `trip.currency`. If the model returns a different number of days, retry once with a correction message, then accept.
  - `stay_node(state) -> {"stay": dict}` — `research_and_extract(StayReport, …, STAY_TOOLS)`; prices in `trip.currency`; `soft_fail`.
  - `packing_node(state) -> {"packing": dict}` — `structured(PackingList, …)`; uses climate/forecast, activities, special requirements; `soft_fail`.
  - `budget_node(state) -> {"budget": dict}` — `structured(BudgetReport, …, effort="medium")` with itinerary costs, stay estimates, logistics, exchange rate; then `compute_totals`.
  - `compute_totals(report: BudgetReport, travellers: int) -> BudgetReport` — overwrites `total_low/high` with the sums of `lines`, `per_person_* = total / max(travellers, 1)`, rounded to 2 decimals; sets `fits_budget` prefix `"Within budget"` / `"Over budget"` when `trip.budget_amount > 0` (compare `total_high`).

- [ ] **Step 1: Failing tests:**
  - `test_compute_totals_ignores_model_arithmetic`: lines (100–200, 50–75), model totals 999 → `total_low == 150`, `total_high == 275`, 2 travellers → `per_person_high == 137.5`.
  - `test_budget_over_budget_flag`: `budget_amount=200`, `total_high=275` → `fits_budget.startswith("Over budget")`.
  - `test_itinerary_retries_on_wrong_day_count`: structured returns 4 days then 5 days for `duration_days=5` → called twice, result has 5 days.
  - `test_packing_soft_fails`: structured raises → `{"packing": {}, "errors": [...]}`.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** run → PASS.
- [ ] **Step 5: Commit** `feat: itinerary, stay, packing and budget agents`

---

### Task 10: Review and revision routing

**Files:**
- Create: `src/trip_planner/agents/review.py`
- Test: `tests/test_review.py`

**Interfaces:**
- Produces:
  - `review_summary(state) -> dict` — compact data for the terminal: `{destination, dates, days: [(day_number, title)], news_status, alert_count, budget_range, stay_areas, errors}`.
  - `review_node(state) -> dict` — `answer = interrupt({"type": "review", "summary": review_summary(state)})`; `answer` is `{"approved": True}` or `{"feedback": str}`; returns `{"approved": True}` or `{"approved": False, "feedback": [text]}`. If `state` was started with `auto_approve` (config `configurable.auto_approve`), returns approved without interrupting.
  - `route_after_review(state) -> Literal["pdf", "revise"]`.
  - `revise_node(state) -> {"revision": dict}` — `structured(RevisionPlan, …, effort="low")` choosing which agents the latest feedback affects (prompt lists each agent and what it owns).
  - `route_revision(state) -> list[str]` — stage order `[{"destination","news","logistics"}, {"itinerary"}, {"stay","packing"}, {"budget"}, {"pdf"}]`; returns the chosen agents that sit in the **earliest** stage containing any chosen agent; empty choice → `["itinerary"]`.

- [ ] **Step 1: Failing tests:**
  - `test_route_revision_earliest_stage`: agents `["packing","news"]` → `["news"]`; `["stay","packing","budget"]` → sorted `["packing","stay"]`; `["pdf"]` → `["pdf"]`; `[]` → `["itinerary"]`.
  - `test_review_interrupt_feedback`: tiny graph with `review` node + InMemorySaver; resume `{"feedback": "swap day 3 for a beach day"}` → `approved is False`, `feedback == ["swap day 3 for a beach day"]`.
  - `test_review_auto_approve`: config `{"configurable": {"auto_approve": True}}` → no interrupt, `approved is True`.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** run → PASS.
- [ ] **Step 5: Commit** `feat: human review and partial re-run routing`

---

### Task 11: PDF builder agent and renderer

**Files:**
- Create: `src/trip_planner/pdf/{__init__,render}.py`, `src/trip_planner/agents/pdf_builder.py`
- Test: `tests/test_render.py`

**Interfaces:**
- Produces:
  - `render_pdf(state: TripState, path: Path) -> Path` (ReportLab Platypus, A4). Sections in order: cover (title, subtitle, dates, travellers), executive summary + highlights, key alerts box (red for `warning`/`critical`), best time to visit + 12-month climate table, top places and hidden gems (each with a clickable map link `https://www.google.com/maps/search/?api=1&query=<urlencoded "name, destination">`), day-by-day itinerary (one block per day, activities table), where to stay, budget table with totals, getting there & around / visa / advisory / money / connectivity / plugs / emergency numbers, news & events, weather forecast table (if any), packing checklist (☐ boxes), before you go, sources, footer "Generated <date> · AI-generated plan — verify bookings, visas and advisories with official sources". Any missing section (empty dict) renders "This section is not available: <error if any>". Font: register the first existing TTF among `/System/Library/Fonts/Supplemental/Arial Unicode.ttf`, `/Library/Fonts/Arial Unicode.ttf`, `/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf`; otherwise Helvetica, and text is encoded to cp1252 with `errors="replace"`. All text is XML-escaped before going into `Paragraph`.
  - `pdf_node(state) -> {"document": dict, "pdf_path": str}` — `structured(TripDocument, …, effort="medium")` from all section dicts + feedback; then `render_pdf` to `config.OUTPUT_DIR / f"{slug(destination)}-{YYYYMMDD-HHMM}.pdf"` (creates the folder). If the document call fails, render with a fallback document built from the trip details (title = destination) so the PDF still exists.

- [ ] **Step 1: Failing tests** (fixture `full_state` in `conftest.py` with every section filled):
  - `test_render_creates_pdf`: file exists, starts with `b"%PDF"`, `pypdf`-free check: size > 5 KB.
  - `test_render_with_missing_sections`: `news={}`, `stay={}`, `errors=["news: boom"]` → renders without exception.
  - `test_render_handles_non_latin_text`: place names `"京都"`, `"മൂന്നാർ"`, `"🌄 sunrise"` → renders without exception.
  - `test_render_escapes_markup`: a description `"<b>Tea & coffee</b>"` → no exception.
  - `test_pdf_node_falls_back_when_document_fails`: `structured` raises → `pdf_path` exists.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** run → PASS; open one generated PDF from the test's tmp dir and check the layout by eye.
- [ ] **Step 5: Commit** `feat: PDF builder agent and renderer`

---

### Task 12: Graph wiring and offline end-to-end test

**Files:**
- Create: `src/trip_planner/graph.py`, `tests/test_graph.py`

**Interfaces:**
- Produces: `build_graph(checkpointer=None) -> CompiledStateGraph` (defaults to `InMemorySaver()`). Edges:
  - `START→intake`; `intake →route_after_intake→ {clarify, facts}`; `clarify→intake`
  - `facts→destination`, `facts→news`, `facts→logistics`
  - `destination→itinerary`, `news→itinerary`, `logistics→itinerary` (three separate edges, **not** `add_edge([...], "itinerary")`, so partial re-runs still trigger)
  - `itinerary→stay`, `itinerary→packing`; `stay→budget`, `packing→budget`
  - `budget→review`; `review →route_after_review→ {pdf, revise}`; `revise →route_revision→` any of `destination, news, logistics, itinerary, stay, packing, budget, pdf`; `pdf→END`

- [ ] **Step 1: Failing tests** (fixture monkeypatches every LLM entry point — `structured` returns a canned model per schema, `research_and_extract` returns canned reports — and every network tool):
  - `test_graph_happy_path`: invoke with `{"user_request": "5 days in Munnar"}` and `auto_approve` → final state has `pdf_path` on disk and each of `destination, news, logistics, itinerary, stay, packing, budget, document` non-empty; `itinerary` node ran once.
  - `test_graph_clarify_then_continue`: first intake result has `missing_info`; stream until interrupt of type `"clarify"`; resume `"5 days"`; second intake has none → reaches `review` interrupt.
  - `test_graph_revision_reruns_from_itinerary`: resume review with feedback; `RevisionPlan(agents=["itinerary"])`; then approve → `itinerary`, `stay`, `packing`, `budget` each ran twice, `destination` once, PDF exists.
  - `test_graph_survives_failed_news_agent`: news raises → PDF still created, `errors` mentions `news`.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement `graph.py`. **Step 4:** `uv run pytest -v` → all tests pass.
- [ ] **Step 5: Commit** `feat: wire the trip planning graph`

---

### Task 13: Terminal app and README

**Files:**
- Create: `src/trip_planner/cli.py`, `README.md`
- Modify: `src/trip_planner/__init__.py` (`main = cli.main`)
- Test: `tests/test_cli.py`

**Interfaces:**
- Produces: `main(argv: list[str] | None = None) -> int`. Usage: `uv run trip-planner ["trip description"] [--yes] [--out DIR] [--model MODEL]`. No description → prompt for it. Flow: `config.load_env()`; build graph; `thread_id = uuid4()`; loop `graph.stream(input_or_Command, config, stream_mode=["updates", "custom"], subgraphs=True)`:
  - `custom` events → dim line `"[destination] 🔎 web search: best time to visit Munnar"`.
  - `updates` with a node name → `"✓ <Agent label> done"`; when `errors` arrive, print them in yellow.
  - `__interrupt__` → clarify: print questions, `Prompt.ask` an answer; review: print summary (rich table: days, news status, alert count, budget range, stay areas, errors) and ask "Press Enter to build the PDF, or describe changes"; resume with `Command(resume=...)`.
  - End: print the PDF path. `TripPlannerError` / `anthropic.AuthenticationError` → red message (auth: "Run `ant auth login` or set ANTHROPIC_API_KEY in .env") and exit code 1. Ctrl-C → exit 130.
- README: what it does, setup (`uv sync`, `ant auth login` or `.env`), usage examples, agents list, data sources, cost note (one plan runs ~8 Claude agents with web search), and that LangSmith tracing works by setting `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY`.

- [ ] **Step 1: Failing tests** (graph fixture from Task 12, input via monkeypatched `Prompt.ask`):
  - `test_cli_auto_approve_prints_pdf_path`: `main(["3 days in Munnar", "--yes"])` returns 0 and output contains `".pdf"`.
  - `test_cli_auth_error_exit_code`: intake raises `anthropic.AuthenticationError` → returns 1 and output contains `"ant auth login"`.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** `uv run pytest -v` → all pass.
- [ ] **Step 5: Commit** `feat: terminal app and README`

---

### Task 14: Live smoke test (needs credentials)

- [ ] **Step 1:** The user runs `ant auth login` (or puts `ANTHROPIC_API_KEY` in `.env`).
- [ ] **Step 2:** `uv run trip-planner "4 days in Munnar, Kerala next month for two, we love tea estates, waterfalls and local food, mid-range budget in INR"` → progress lines for each agent, a review prompt; approve → PDF path printed.
- [ ] **Step 3:** Open the PDF; check: every section present, itinerary has 4 days, budget totals equal the sum of lines, news items have source links, forecast table present (trip within 16 days).
- [ ] **Step 4:** Run once more with a change at review ("make day 2 a relaxed day") → only itinerary/stay/packing/budget/pdf re-run (watch progress lines).
- [ ] **Step 5:** Record observed cost/time per run in the README.

---

## Later phases (not in this plan)

Web interface + API, saved plans, embedded maps/photos, non-Latin PDF translations, prompt caching for repeated runs.
