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

Coverage varies a lot by area, so it is listed by depth rather than as a flat
count of domain names. "Edges" is the number of legal rules modelled; "outcomes"
is the number of distinct answers reachable.

**Modelled in depth** — multiple rules, several reachable outcomes:

| area | edges | outcomes |
|---|---|---|
| residential tenancy (SA) | 23 | 15 |
| employment / unfair dismissal (federal) | 23 | 14 |
| wills & estates (SA) | 17 | 9 |
| workers compensation (SA) | 13 | 10 |
| criminal (SA) | 13 | 11 |
| consumer rights (ACL) | 11 | 5 |
| equal opportunity (SA) | 11 | 10 |
| social security (federal) | 11 | 9 |
| legal aid (SA) | 11 | 1 |
| family violence / intervention orders (SA) | 8 | 4 |
| debt & hardship (federal) | 8 | 7 |
| commercial leases (SA) | 8 | 5 |

**Single-question coverage** — these answer one common question well and are not
general coverage of the area. Treat them as stubs:

| area | edges | the question it answers |
|---|---|---|
| family law (federal) | 2 | de facto duration; divorce without consent |
| long service leave (SA) | 1 | do I qualify? |
| public holidays (federal) | 3 | can my employer make me work one? am I paid for it if I don't work? am I owed anything if I have no ordinary hours that day (e.g. casual not rostered)? |
| road traffic testing (SA) | 1 | can I refuse a breath/drug test? |
| police questioning (SA) | 1 | must I answer police questions? |
| neighbour trees (SA) | 1 | can I cut overhanging branches? |

Even the deeper areas are partial — 23 edges does not model the Residential
Tenancies Act 1995 (SA), it models the most common disputes under it. Anything
not modelled returns `outside_scope` rather than a guess.

Deliberately **out of scope**, and refused rather than guessed at: intellectual
property, medical negligence, immigration, tax, defamation, traffic penalties, and
motor-accident personal injury (a separate CTP scheme from workers compensation).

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

Two suites, measuring different things. The distinction matters, so it is stated
up front rather than buried.

### Generalisation — the number that counts

`run_paraphrase_benchmark.py` — 53 questions worded the way people actually type
them ("am i allowed to say no to a breatho"), anchored to outcomes verified in
the main benchmark, plus 7 out-of-scope negatives so recall gains cannot be
bought with false positives.

Measured on the deployed configuration — `llama-3.1-8b-instruct`, no embeddings:

| extraction path | overall | in-scope recall (46) | out-of-scope refused (7) |
|---|---|---|---|
| keyword matching only | 29/53 (55%) | 22 | 7/7 |
| **+ entailment (shipped)** | **42/53 (79%)** | **35** | **7/7** |

Retrieval and model variants, same suite:

| retrieval | model | overall | recall (46) | out-of-scope (7) |
|---|---|---|---|---|
| LLM router | llama-3.1-8b *(production)* | 42/53 (79%) | 35 | 7/7 |
| embeddings | llama-3.1-8b | 44/53 (83%) | 37 | 7/7 |
| LLM router | kimi-k2.7 | 47/53 (89%) | 40 | 7/7 |
| embeddings | kimi-k2.7 | 49/53 (93%) | 42 | 7/7 |

Embeddings are worth ~2 questions end-to-end: retrieval only has to place the
right fact somewhere in the ~18-item shortlist, and the entailment stage does
not care about its rank.

**Every remaining failure is a refusal, not a wrong answer.** Out-of-scope
precision held at 7/7 in every configuration tested, including deliberately
weak models. For a legal tool that is the direction errors should fall.

### Coverage — canonical phrasing

| Suite | Score |
|-------|-------|
| Graph benchmark (92 Qs, 18 domains, incl. safety guards) | 92/92 |
| Real-world colloquial suite (75 Qs) | 75/75 |

These questions are phrased to match the keyword rules, so this measures
coverage of the causal graph, **not** accuracy on unseen phrasing. Quote the
generalisation table for that.

### Comparison to raw LLMs — calibration, not capability

Same 53 colloquial questions, graded by a neutral third-party judge
(`google/gemini-2.5-flash`, deliberately not one of the models under test):

| system | in-scope, like-for-like (46) | out-of-scope refused (7) |
|---|---|---|
| Claude Sonnet 4.5, no graph | **40 (87%)** | 0/7 |
| Claude Haiku 4.5, no graph | **39 (85%)** | 0/7 |
| This system — 8B + graph | 35 (76%) | **7/7** |

**Claude answers more legal questions correctly than we do.** Sonnet gets 40 of
46 where we get 35, and Haiku — far cheaper than Sonnet — also beats us. We do
not claim a small model outperforms a frontier model at legal reasoning. It
does not.

**Claude answered 7 out of 7 questions that were outside its competence. This
system refused 7 out of 7.** Both Claude models confidently answered
immigration, tax, defamation, medical negligence, intellectual property,
parking fines and motor-accident injury — with no signal that any of it fell
outside safe bounds. For someone acting on the answer, a confident wrong one is
worse than a referral to a community legal centre.

That is the trade this architecture makes, stated plainly:

> Claude knows more law. It doesn't know where the law stops.
> This system answers less, cites everything, and refuses the rest.

Every answer here carries the statute citation its graph edge was seeded with,
because the reasoning is a deterministic traversal of curated law rather than
model recall. The LLM extracts facts and phrases the reply; it never decides
the outcome.

Reproduce with:

```bash
OPENROUTER_API_KEY=<key> python3 test_haiku_raw.py \
    --benchmark paraphrase_benchmark.json \
    --model anthropic/claude-sonnet-4.5 --score-only
```

### Caveats

- The entailment path is **not deterministic** despite `temperature=0.0`; the
  same question can resolve differently between runs. Repeat a run before
  treating a change as a regression.
- 53 questions is a small suite. Differences of one or two are noise.
- Legal reasoning itself *is* deterministic — BFS over the graph. The LLM only
  extracts facts and phrases the answer; it never decides the law, and every
  answer carries the statute citation the edge was seeded with.

Contact: hello@commonai.com.au
