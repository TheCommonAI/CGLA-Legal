# Common. Law (CGLA-Legal)

Statute-grounded legal information for **South Australian and federal (Australia-wide) law**.
All legal reasoning is deterministic traversal of a temporally-bounded causal graph — the LLM
only extracts facts from plain English and narrates the graph's outcome. Every answer cites
the statute it came from. No generation of legal conclusions, no hallucinated law.

> **This tool provides legal information, not legal advice.** It is a research project by the
> Common. Team and is not affiliated with Legal Aid SA, any Community Legal Centre, or any
> government body.

## How it works

```
Question (+ user's state)
  │
  ├─ jurisdiction guard      ← non-SA state + SA-law matter → fail safe (outside_scope)
  ├─ keyword pre-pass        ← regex/arithmetic, 0ms, no LLM
  │     └─ BFS over causal graph → statute-cited outcome
  └─ constrained classifier  ← LLM selects facts from the graph's own vocabulary
        └─ BFS over causal graph → statute-cited outcome, or outside_scope
```

- **`causal_graph.py`** — NetworkX MultiDiGraph over SQLite; edges carry confidence,
  jurisdiction, validity window, and statute citation. Conjunction gates for AND-logic.
- **`seed.py`** — every edge in the graph, each with its exact statute section.
- **`query.py`** — pipeline: jurisdiction guard, keyword pre-pass, LLM fallback, explanation.
- **`classifier.py`** — constrained LLM classifier (selects only from graph node vocabulary).
- **`app.py`** — Flask routes; UI lives in `templates/`, fonts in `static/`.

## Coverage

14 domains: residential tenancy (SA), unfair dismissal, employment rights, general
protections, consumer rights (ACL), debt & hardship, family violence / intervention
orders (SA), workers compensation (SA), equal opportunity (SA), wills & estates (SA),
criminal (SA), legal aid (SA), social security, commercial leases (SA).

State-specific matters are answered **for SA only** — the UI asks the user's state and
the jurisdiction guard refuses to apply SA law to other states. Federal matters apply
Australia-wide.

## Run it

```bash
pip install -r requirements.txt
python3 app.py                 # Flask on :5001 (needs OPENROUTER_API_KEY, or Ollama locally)
python3 main.py                # interactive terminal CLI
python3 run_benchmark.py       # 81-question benchmark (must be 81/81)
python3 real_world_test.py     # 75 colloquial real-world questions
```

Set `OPENROUTER_API_KEY` for the production LLM. Without any LLM the graph still answers
keyword-resolved questions; only the prose explanation degrades.

## Deploy

Railway builds the `Dockerfile` (slim, no Ollama) and runs `start.sh` (gunicorn,
`WEB_CONCURRENCY` workers × `GUNICORN_THREADS` threads, preloaded graph). Required env:
`OPENROUTER_API_KEY`, `ADMIN_PASSWORD`. Optional: `DATA_DIR` (persistent volume for
feedback + share links), `OPENROUTER_MODEL`, `TRUSTED_PROXY`.

## Bot protection

Simple per-IP token-bucket rate limits are built into `app.py` (no extra dependencies):

| Route | Limit |
|-------|-------|
| `POST /query` | 10 / min |
| `POST /feedback` | 10 / min |
| `POST /share` | 20 / min |
| `/admin/*` | 30 / min |
| everything else | 120 / min |

Set `TRUSTED_PROXY=true` on Railway/reverse-proxy deploys so the real client IP
is used. `/robots.txt` disallows `/query`, `/feedback`, `/share`, and `/admin`.
Admin and share pages also carry `X-Robots-Tag: noindex`.

Limits auto-disable in Flask `TESTING` mode so the benchmark suites keep passing.

## Benchmarks

| Suite | Score |
|-------|-------|
| Graph benchmark (82 Qs, 14 domains, incl. safety guards) | **82/82** |
| Real-world colloquial suite (75 Qs) | **75/75** |
| Claude Sonnet 4.5 raw, no graph (same core 68) | 57/68 |
| Claude Haiku 4.5 raw, no graph (same core 68) | 45/68 |

Contact: hello@commonai.com.au
