# CLAUDE.md — CGLA-Legal

## What this is

A Flask web app that answers South Australian and federal legal questions using a **temporally-bounded causal graph** (not an LLM). The LLM only handles two narrow tasks: extracting structured facts from plain English, and translating graph outcomes into a plain-English sentence. All legal reasoning is graph traversal.

Deployed at: **Railway** (linked to `github.com/robot-time/CGLA-Legal`). Push to `main` → auto-deploys.

---

## File map

| File | Role |
|------|------|
| `app.py` | Flask web UI. Single-file HTML+CSS+JS+routes. `/query`, `/feedback`, `/admin/feedback`, `/health`. |
| `causal_graph.py` | `LegalCausalGraph` — NetworkX MultiDiGraph backed by SQLite (`legal_graph.db`). Temporally-bounded edges (valid_from/valid_until), jurisdiction filtering, AND-gate conjunction edges, BFS traversal. |
| `query.py` | Full query pipeline: keyword pre-pass → Qwen/Anthropic fact extraction → graph traversal → LLM explanation. `query_legal_graph()` is the main entry point. |
| `seed.py` | `seed_legal_priors()` — seeds all static legal edges into the graph on first run. |
| `feedback_loop.py` | Automated trial-based learning loop (programmatic, not user-facing). Strengthens/weakens edges based on oracle outcomes. |
| `user_feedback.py` | `FeedbackStore` — stores user-submitted feedback (web UI "Flag this answer") in `legal_graph.db`. Auto-weakens wrong-outcome edges; queues others for manual review via `/admin/feedback`. |
| `legal_agent.py` | `LegalAgent` — epsilon-greedy agent used by the automated feedback loop. |
| `legal_environment.py` | Oracle environment for the automated training loop. |
| `austlii_parser.py` | Parses AustLII statute pages into graph edges. |
| `legalbench_runner.py` | Benchmark runner against LegalBench tasks. |
| `ablation.py` | Ablation study runner. |
| `seed.py` | All static prior-knowledge legal edges. |
| `start.sh` | Railway startup: starts Ollama, waits, pulls model, then launches gunicorn. |
| `Dockerfile` | python:3.11-slim + Ollama installer + gunicorn. |
| `requirements.txt` | flask, gunicorn, networkx, requests, anthropic. |

---

## How the query pipeline works

```
User plain English
  │
  ├─ Pass 1: _keyword_facts()  ← no LLM, instant, handles arithmetic (bond calc, debt age)
  │     └─ graph.traverse_causal_chain() → outcomes?
  │           YES → explain_outcome() → LLM translates to plain English → return
  │
  └─ Pass 2: extract_facts_from_text() ← Qwen or Claude claude-haiku-4-5-20251001
        └─ graph.traverse_causal_chain() → outcomes?
              YES → explain_outcome() → return
              NO  → outside_scope → OUT_OF_SCOPE_MESSAGE
```

**LLM priority:** `ANTHROPIC_API_KEY` env var → Claude claude-haiku-4-5-20251001. Fallback: Ollama local at `http://localhost:11434`. Both are in `_call_llm()` in `query.py`.

---

## How the graph works

- `legal_graph.db` holds the graph as JSON snapshots in `graph_store` table.
- Every edge has: `cause`, `effect`, `confidence`, `trial_count`, `valid_from`, `valid_until`, `jurisdiction`, `source` (statute), `provenance`.
- **Conjunction gates** (AND-logic): stored separately in `graph_store WHERE name='conjunction_gates'`. Fire only when ALL prerequisites are in the derived fact set. Used for legal_aid_eligible (needs both financial + matter scope conditions).
- `traverse_causal_chain()` does BFS from input facts, following edges valid on `as_of` date, in the right jurisdiction, above `min_confidence`.
- Terminal outcome nodes end with suffixes like `_eligible`, `_invalid`, `_valid`, `_breach`, etc.

---

## User feedback loop

Added 2026-06-23. Every web answer has a **"Flag this answer"** button:

- **wrong_outcome** → `FeedbackStore.apply_to_graph()` auto-weakens the edges that caused the bad outcome (confidence −0.1 per fact). Fires immediately on submission.
- **should_be_answerable** → stored for manual review. Signals a graph gap.
- **incomplete / law_changed / other** → stored for manual review only.

Admin page: `/admin/feedback` — lists all submissions, lets you apply any pending item to the graph with one click.

---

## Key legal areas covered

SA: residential tenancy, family violence / IVO, wills & estates, workers compensation, equal opportunity, commercial leases, legal aid, criminal law (assault, bail, theft).

Federal: unfair dismissal, employment rights, consumer protection (ACL), debt & hardship, social security / Centrelink.

Fact strings are defined in `query.py` `FACT_EXTRACTION_PROMPT` — any new area needs fact strings added there AND corresponding edges added to `seed.py`.

---

## Environment variables

| Variable | Purpose |
|----------|---------|
| `ANTHROPIC_API_KEY` | Enables Claude claude-haiku-4-5-20251001 for fact extraction (Railway production). Without it, falls back to Ollama. |
| `LLM_MODEL` | Ollama model name (default: `qwen2.5-coder:7b`). |
| `PORT` | Port for gunicorn (Railway sets this automatically). |

---

## Adding a new legal area

1. Add fact strings to `FACT_EXTRACTION_PROMPT` in `query.py`
2. Add keyword detection to `_keyword_facts()` in `query.py`
3. Add causal edges to `seed.py` (cause → effect, with statute source)
4. Delete `legal_graph.db` locally and restart to re-seed, OR call `cg.seed(new_edges)` manually
5. Test with `python3 main.py` (interactive terminal) before pushing

---

## Deploy

```bash
git add -A && git commit -m "..." && git push origin main
# Railway auto-deploys from main branch
```

Local dev:
```bash
python3 app.py          # starts on :5001
# requires Ollama running locally with qwen2.5-coder:7b pulled
# OR set ANTHROPIC_API_KEY in env
```
