# Talent Market Scout Agent

A human-in-the-loop AI agent (LangGraph + LangChain) that turns a hiring request into an
evidence-backed talent-market brief: open-role volume, compensation, in-demand skills, and
hiring outlook. Built for the Joveo AI Enablement Intern technical assessment.

## What it does
1. **Intake** a hiring request (role, location, optional details) into a typed graph state,
   applying any preferences the user's long-term memory already holds.
2. **Clarify (HITL):** ambiguous requests pause via `interrupt()`, show 1-3 questions, and resume
   on the same thread with `Command(resume=...)`. Clear requests skip the pause.
3. **Plan + approve (second HITL pause):** drafts a search plan (title variants, Adzuna country
   code, currency, date range, target postings), then pauses again so the user can **approve or
   edit the plan before anything is fetched**.
4. **Fetch:** calls the **Adzuna API exposed as a LangChain `@tool` bound to the model** - the
   model chooses what/where/days and may use up to 3 pages per fetch.
5. **Enough?** Too few postings -> broaden (wider dates/titles) and re-fetch, max 2 retries, then
   proceed and say so in the brief.
6. **Analyse in parallel batches** (>200 postings split via LangGraph's `Send` API, which fans
   batches out concurrently): demand, compensation (median + middle 50% + disclose share,
   annualised, one currency), skills (once per posting, spelling variants merged).
7. **Brief:** Pydantic-structured JSON + Markdown with summary, confidence-tagged insights,
   recommendations (title, salary band, top skills), one hiring outlook, and run notes.

## Architecture (graph)
`intake -> clarify_check -> (clarify_pause | plan) -> plan_pause -> fetch -> enough_check
-> (broaden | dispatch) -> analyze_batch (Send) -> merge -> write_brief -> END`

- **Clarify branch:** `clarify_pause` resumes **forward** into `plan` (never back into
  `clarify_check`); a `clarified` flag guarantees a run cannot loop on the pause.
- **Plan branch:** `plan_pause` always continues forward into `fetch`, so the second pause also
  cannot loop; edits are applied in the same node and re-validated (country code, currency).
- **Broaden loop:** `broaden` loops back into `fetch` at most twice, then `dispatch` proceeds
  with what it has and the brief says so.
- **State:** `state.ScoutState` (typed, fields documented inline). Append-only reducers for
  `postings`, `batch_results`, `assumptions`; `add_messages` for the LLM/tool trace.
- **Checkpointer:** `MemorySaver`, so a paused run resumes on the same `thread_id`.
- **Store (long-term memory):** a LangGraph `BaseStore` compiled into the graph; nodes declare a
  `store: BaseStore` parameter and LangGraph injects it. Preferences live under the
  `("preferences", user_id)` namespace. `memory.FileStore` subclasses `InMemoryStore` and
  mirrors writes to `.cache/long_term_memory.json`, so memory survives restarts; swap in
  `PostgresStore`/`SqliteStore` for production without touching the nodes.
- **Conditional edges:** `route_clarity` (clarify-or-skip) and `route_enough` (enough-or-broaden).
- **Numbers are deterministic** (`analysis.py`) so every figure traces to real postings; the LLM
  writes narrative only via `with_structured_output` (Pydantic), behind a retry/fallback ladder
  with a deterministic last resort.

## Good to have & stretch (what's covered)

| Assessment item | Where |
|---|---|
| Minimal web UI that handles the pause | `app.py` (Streamlit, one page, both pauses) |
| Deployed app with a link | live on Streamlit Community Cloud (public, keys in Secrets) - "Deploying" below |
| Second pause: approve/edit the plan before fetching | `plan_pause` node in `graph.py` |
| Parallel batch analysis with `Send` | `make_batches` fans out 200-posting batches concurrently |
| Retries / fallback model on malformed LLM output | `_structured` ladder in `graph.py`: primary model x `LLM_STRUCTURED_ATTEMPTS`, then `GEMINI_FALLBACK_MODEL` if set, then the deterministic fallback |
| Stretch: long-term memory via a LangGraph Store | `graph.py` (`_load_prefs`/`_remember`) + `memory.FileStore` |

## Project structure
| File | Role |
|---|---|
| `main.py` | CLI entry point; runs the graph, handles both interrupts, writes `brief.json` / `brief.md` |
| `app.py` | Minimal web UI (Streamlit) that drives the same graph and both pauses |
| `graph.py` | Nodes, routing, both interrupts, LLM prompts, retry/fallback ladder |
| `state.py` | Typed `ScoutState` with reducers |
| `schemas.py` | Pydantic models for all structured output |
| `tools.py` | Adzuna `@tool` (cache, quota guard, normalisation, dedupe) |
| `analysis.py` | Deterministic stats: skill matching, salary annualisation, batch merge |
| `memory.py` | `FileStore` - a LangGraph `Store` that persists preferences to a JSON file |
| `llm.py` | Gemini client (`ChatGoogleGenerativeAI`) + optional fallback model |
| `.env.example` | Template for the required keys |

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env    # then fill in your real keys; .env is git-ignored, never commit it
```
Keys: a Gemini API key from Google AI Studio and free Adzuna credentials from
developer.adzuna.com. Put them in `.env` next to the source files.

## How to run (CLI)
```bash
# Clear request -> clarifying pause is skipped, the plan pause shows the drafted plan:
python main.py --role "Data Analyst" --location Bangalore
#   PAUSED. Proposed search plan - Enter approves it, or paste edits as JSON:
#    { "title_variants": ["Data Analyst", ...], "country": "in", "days": 30, ... }
#   Edits as JSON (Enter = approve as proposed): {"days": 60, "target_postings": 150}

# Ambiguous request -> TWO pauses: questions, then the plan:
python main.py --role "Engineer" --location Texas
#   PAUSED. Clarifying questions:
#    - Which engineering specialisation (software, mechanical, civil)?
#    - Which city or area in Texas?
#   Answers as JSON (or press Enter to skip): {"role": "Software Engineer", "location": "Austin"}
#   ... then the plan pause as above.

# Save a run (brief.json, brief.md, questions.json land in the folder)
python main.py --role "Data Analyst" --location Bangalore --out samples/clear_request --thread run-clear

# Fully non-interactive (skips questions, approves the plan) - useful for scripts:
python main.py --role "Data Analyst" --location Bangalore --auto

# Check how many Adzuna calls are left today
python main.py --quota
```

## How to run (web UI)
```bash
streamlit run app.py    # http://localhost:8501
```
One page: the request form (with a user-id field for memory), then the clarifying pause (answer
as JSON or skip), the plan pause (editable fields + "Approve & fetch" / "Apply my edits"), then
the rendered brief with confidence chips and the outlook badge. The graph lives in
`st.session_state`, so a paused thread survives Streamlit's script reruns and resumes where it
stopped.

## Long-term memory (stretch goal)
Preferences (currency, seniority, remote) are stored per user id in a LangGraph `Store`:
```bash
# Run 1: pin a currency - it is remembered for this user
python main.py --role "Data Analyst" --location "New York" --currency USD --user csm-acme

# Run 2 (separate process): the intake node applies the remembered currency and notes it
python main.py --role "Data Scientist" --location Austin --user csm-acme
```
The web UI has a user-id field that does the same. If a remembered currency disagrees with the
market's currency, the brief says so honestly (no FX conversion - see limitations). Memory lives
in `.cache/long_term_memory.json`; delete that file to reset it.

## Deploying
Deployed on Streamlit Community Cloud; you only need your keys:
1. Push to GitHub; on share.streamlit.app create a new app from the repo (main file: `app.py`).
2. Put `GEMINI_API_KEY`, `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` (and optionally `GEMINI_FALLBACK_MODEL`,
   `LLM_STRUCTURED_ATTEMPTS`) in the app's Secrets (Manage app -> Settings -> Secrets) - never
   commit them; locally they stay in `.env`.
3. Keep the app **public** (Settings -> Sharing -> "Anyone with the link"): a private app shows
   visitors a login wall instead of the UI.
Caveats: the app sleeps after inactivity - the first load then takes about a minute to wake. The
checkpointer (`MemorySaver`) is per-session in-memory, so a paused run resumes within the same
browser session (preferences DO survive restarts via `FileStore`, but the Cloud container is
ephemeral across reboots). For production, move the checkpointer to `SqliteSaver`/`PostgresSaver`.

## Sample runs
Record a run into a folder with `--out`; each run writes `brief.json`, `brief.md` and
`questions.json` (the questions the agent asked, the answers given, and the final plan):

- `python main.py --role "Data Analyst" --location "Bangalore" --out samples/clear_request --auto`
  - clear request: goes straight through, no clarify pause.
- `python main.py --role "Engineer" --location "Texas" --out samples/ambiguous_request`
  - ambiguous request: triggers the clarifying pause; paste your answers as JSON, e.g.
  `{"role": "Mechanical Engineer", "location": "Austin"}`, then press Enter to approve the plan.

Delete the folder and re-run any time for fresh data (or add `--auto` to skip both pauses).

## Design decisions
- **Deterministic numbers, LLM narrative.** Every figure is computed in `analysis.py` from real
  postings; the LLM only phrases the summary/recommendations through `with_structured_output`,
  with a deterministic fallback if it fails. This keeps "every number traces back to real
  postings" true, which passing postings through an LLM would break.
- **Rule-first clarity check.** A small rule list (bare "Engineer", whole-state "Texas") catches
  obvious ambiguity without an LLM call; the LLM judges the rest. Only genuinely ambiguous
  requests pause.
- **Tool bound to the model.** `adzuna_search` is a `@tool` bound via `bind_tools`; the model
  decides what/where/days/pages, with safe defaults filled per call and a direct-call fallback
  if the model misbehaves.
- **Two pauses, both loop-proof.** Each pause resumes strictly forward into the next node, so no
  routing cycle can re-trigger it; resume values are explicit markers (`skipped`/`approved`)
  because LangGraph re-raises an interrupt on a falsy resume.
- **Retry ladder, not just try/except.** Structured calls retry the primary model, then an
  optional fallback model, then a deterministic builder - so malformed output degrades
  gracefully instead of crashing the run.
- **Store as a subclass, not a rewrite.** `FileStore` extends `InMemoryStore` (still a standard
  `BaseStore`, injectable exactly as the docs describe) and only adds persistence, so the nodes
  contain no storage code at all.
- **Confidence tags.** High: >=30 postings behind the insight. Medium: 10-29. Low: <10
  (directional only). Compensation confidence uses the *disclosing* subset.

## Known limitations
- **Salary disclosure is low in India**; medians come from the disclosing subset and the
  disclose share is reported in the brief. Pay is annualised (hourly x2080, monthly x12) and
  shown in one currency per run - no FX conversion between markets.
- **Skill extraction is lexicon/regex based.** Variants are merged (Postgres/PostgreSQL,
  nodejs/node.js, golang/Go), but bare "Go" is deliberately not matched (it collides with
  "go-to-market"), and skills outside the lexicon are not counted.
- **Country inference:** the model proposes an Adzuna country code and it is validated against
  known markets; an unmapped city falls back to `ADZUNA_COUNTRY` (default `in`).
- **Dedupe collapses identical (title, company, location) postings**, which can slightly
  undercount multiple openings at one employer.
- **Responses are cached** in `.cache/` (keyed per query) and never expire; delete `.cache/`
  for fresh data. A quota guard (`MAX_ADZUNA_CALLS`) stops calls before the Adzuna free tier
  limit (250/day) is hit.
- **Batching via `Send` activates above 200 postings**; raise `target_postings` in the plan to
  see it live. One fetch page returns at most 50 postings.
- **Long-term memory is file-backed JSON** (`.cache/long_term_memory.json`): fine for a demo,
  no locking for concurrent writers; a production deployment would swap in a database-backed
  Store. The checkpointer remains in-memory, so a paused run must resume within the same
  server process.
- **The web UI is a minimal demo surface** (Streamlit Cloud, single instance, no auth) - the
  graph, pauses and memory behave exactly as in the CLI.
