# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

**Common. Law** — a Flask web app that answers SA and federal legal questions using a temporally-bounded causal graph. The LLM handles only two things: extracting structured facts from plain English, and translating graph outcomes into a plain-English sentence. All legal reasoning is deterministic BFS graph traversal.

Deployed at Railway (linked to `github.com/robot-time/CGLA-Legal`). Push to `main` → auto-deploys.

**Repo layout:** production code at root (`app.py` routes-only, UI in `templates/`, fonts in `static/`); the original RL research stack lives in `research/` and is NOT imported by production. `main.py` is a slim interactive query CLI. The Docker image is slim (no Ollama — OpenRouter is the production LLM; `start.sh` only starts Ollama locally when the binary exists and no cloud key is set).

---

## Commands

```bash
# Local dev
python3 app.py              # Flask on :5001; needs Ollama OR OPENROUTER_API_KEY set

# Interactive terminal query (useful for quick manual testing)
python3 main.py

# Benchmark (81 questions, all domains)
python3 run_benchmark.py
python3 run_benchmark.py --fail-only          # failures only
python3 run_benchmark.py --ids T001,U002      # specific questions
python3 run_benchmark.py --domain tenancy     # one domain
python3 run_benchmark.py --model "anthropic/claude-haiku-4.5"  # different LLM via OpenRouter

# Raw LLM vs graph comparison (no graph — measures LLM knowledge alone)
OPENROUTER_API_KEY=<key> python3 test_haiku_raw.py --score-only
OPENROUTER_API_KEY=<key> python3 test_haiku_raw.py --model "anthropic/claude-sonnet-4.5" --score-only

# Re-seed the graph after changing seed.py
rm legal_graph.db && python3 run_benchmark.py
```

**IMPORTANT:** Delete `legal_graph.db` every time `seed.py` changes. The DB is only seeded when the edge count is zero at startup. Stale DB = old edges silently persist.

---

## Query pipeline

```
Question
  │
  ├─ _keyword_facts()          ← regex/arithmetic, 0ms, no LLM
  │     Sets: jurisdiction, area, facts[]
  │     └─ traverse_causal_chain() → any outcomes?
  │           YES → stream_explain_outcome() → return
  │
  └─ extract_facts_from_text() ← LLM (OpenRouter → Anthropic → Ollama)
        └─ traverse_causal_chain() → any outcomes?
              YES → stream_explain_outcome() → return
              NO  → outside_scope
```

In production (Railway), the large majority of benchmark questions resolve at the keyword pre-pass (0ms). The LLM fallback only fires for questions outside covered domains.

### Critical: BFS ordering determines the primary outcome

`traverse_causal_chain()` returns outcomes in BFS discovery order. The **first element** of `kw["facts"]` that reaches a terminal node wins. This means fact insertion order in `_keyword_facts()` is semantically significant:

- Add MORE SPECIFIC facts first (e.g. `consumer_guarantee_major_failure` before `goods_not_of_acceptable_quality`)
- Add BLOCKING facts first when they should override (e.g. `discrimination_complaint_outside_12_months` must be appended and all competing facts cleared before BFS runs)
- Terminal nodes end with suffixes in `TERMINAL_SUFFIXES` in `causal_graph.py` — if a node is non-terminal, BFS continues through it

### Substring trap in keyword matching

`"age" in text.lower()` matches "mortgage". `"race" in text.lower()` matches "practice". Use root forms carefully. Protected attribute detection in the EO block uses longer forms (`"age discrimination"`, `"racial"`) to avoid false positives on unrelated domains.

### Jurisdiction guard (fail-safe)

`_mentions_other_state()` in `query.py` detects an explicit non-SA state/territory (Melbourne, NSW, Brisbane, etc.). In both `query_legal_graph` and `query_legal_graph_no_explain`, if another state is named **and** the resolved `jurisdiction == "SA"` (i.e. we'd be applying SA *state* law), the pipeline returns `outside_scope` with `SA_ONLY_MESSAGE` instead of confidently applying the wrong state's law. Federal matters (unfair dismissal, ACL consumer, credit, social security) set `jurisdiction="federal"` and are unaffected — they correctly apply Australia-wide. This is why `JG005` (faulty laptop in Perth) still returns a consumer remedy while `JG001` (Melbourne bond) fails safe.

---

## Graph architecture

- **`legal_graph.db`** — SQLite, holds graph as JSON snapshot in `graph_store` table
- Every edge: `cause → effect` with `confidence`, `jurisdiction`, `valid_from`, `valid_until`, `source` (statute citation)
- **Conjunction gates** (AND-logic): stored separately in `graph_store` where `name='conjunction_gates'`. ALL prerequisites must be in the derived fact set before the gate fires. Example: `legal_aid_eligible` requires both `income_below_legal_aid_threshold` AND `matter_within_legal_aid_scope`.
- **Terminal detection**: `_is_terminal_outcome(node)` checks `TERMINAL_SUFFIXES` in `causal_graph.py`. Adding a new terminal type requires adding its suffix there. Removing a suffix from the list makes that node non-terminal, causing BFS to continue through it (used intentionally for `exclusion_clause_void` → `consumer_entitled_to_remedy` chain).

---

## LLM backend priority

`_call_llm()` in `query.py` tries in order:

1. **OpenRouter** (`OPENROUTER_API_KEY` set) — production on Railway, model set by `OPENROUTER_MODEL` env var (default: `meta-llama/llama-3.1-8b-instruct`)
2. **Anthropic SDK** (`ANTHROPIC_API_KEY` set) — direct API fallback
3. **Ollama** local at `http://localhost:11434` — local dev default

When passing a model to `_call_llm()`, a string containing `/` is treated as an OpenRouter model path; otherwise the `OPENROUTER_MODEL` env var is used.

---

## Environment variables

| Variable | Purpose |
|----------|---------|
| `OPENROUTER_API_KEY` | Enables OpenRouter LLM (Railway production) |
| `OPENROUTER_MODEL` | OpenRouter model ID (default: `meta-llama/llama-3.1-8b-instruct`) |
| `ANTHROPIC_API_KEY` | Direct Anthropic API fallback |
| `LLM_MODEL` | Ollama model name for local dev (default: `qwen2.5-coder:7b`) |
| `ADMIN_PASSWORD` | HTTP Basic password for `/admin/feedback` (any username). **Required in production** — if unset, admin routes 404 (fail closed). |
| `DATA_DIR` | Directory for `legal_graph.db` (feedback + share links). Point at a mounted Railway volume to persist across redeploys. Defaults to the app dir. |
| `WEB_CONCURRENCY` | gunicorn worker count (default 2; graph is preloaded once and forked) |
| `GUNICORN_THREADS` | threads per worker (default 4 — LLM calls are I/O-bound) |
| `PORT` | Set automatically by Railway for gunicorn |

---

## Adding a new legal area

1. Add keyword detection to `_keyword_facts()` in `query.py` — set `area`, `jurisdiction`, append fact strings
2. Add fact strings to `FACT_EXTRACTION_PROMPT` in `query.py` (for the LLM fallback path)
3. Add causal edges to `seed.py` with statute citations
4. Add new terminal suffixes to `TERMINAL_SUFFIXES` in `causal_graph.py` if needed
5. Add benchmark questions to `benchmark.json` (strip `//` comments with regex before parsing)
6. Delete `legal_graph.db` and run `python3 run_benchmark.py` to verify

Watch for overlapping keyword triggers across domains. The EO block, employment block, criminal block, and debt block all look for words like "fired", "threatened", "job" — check that a new area's trigger words don't activate existing blocks unintentionally.

---

## User feedback

Every web answer has a "Flag this answer" button:

- `wrong_outcome` → `FeedbackStore.apply_to_graph()` immediately weakens the edges in the causal path (confidence −0.1 per edge)
- `should_be_answerable` → queued for manual review (signals a graph gap)
- Other types → stored only

Admin: `/admin/feedback` — review and apply pending feedback, export as JSON.

---

## Benchmark

`benchmark.json` — 81 questions across 14 legal domains (68 core + 8 `CG*` capability gap-fills covering constructive dismissal, unilateral hour reduction, probation general protections, sub-NES contract variation, casual conversion, consumer service guarantees, executor obstruction, and adverse-action threats + 5 `JG*` jurisdiction/false-positive safety guards). Comments (`// ...`) are stripped with regex before JSON parsing. Each item has `id`, `domain`, `question`, `expected_outcome`, `expected_jurisdiction`, `notes`.

Update `expected_outcome` in `benchmark.json` only when the graph returns a **more specific** terminal than the old expected value (e.g. the system correctly reaches a downstream node the benchmark didn't anticipate). Never change expected outcomes to match wrong answers.

**Benchmark scores (as of 2026-06-26):**
- Graph (keyword pre-pass): 81/81 (100%)
- Real-world colloquial suite (`real_world_test.py`, 75 Qs): 75/75 answered with correct outcomes
- Claude Sonnet 4.5 raw (no graph): 57/68 (84%)
- Claude Haiku 4.5 raw (no graph): 45/68 (66%)
