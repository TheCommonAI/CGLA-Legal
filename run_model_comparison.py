#!/usr/bin/env python3
"""Cost-aware model comparison across the two new held-out benchmarks.

Runs sa_law_benchmark.json + australian_law_benchmark.json through the full
production pipeline for each model and reports:

    Model | Score | Params | Context | Cost

WHAT THIS ACTUALLY MEASURES. Most benchmark questions resolve at the keyword
pre-pass with zero LLM calls, and that path is model-independent. So the spread
between models here is the spread on the FALLBACK path only — the questions the
keyword cache misses. A model that scores the same as another is not
necessarily equivalent; it may just have been asked less. `llm_calls` and
`llm_questions` are reported for exactly this reason: read the score next to
how much work the model was actually given.

COST is computed from measured token counts priced at OpenRouter's published
per-token rates, for every model including the ones executed on Ollama Cloud.
Ollama Cloud is a flat subscription, so its marginal dollar cost is zero and
would make the column useless for comparison. Pricing is fetched live from
/api/v1/models, not hardcoded.

Each model runs in its own subprocess: query.py resolves its backend from env
at import time, so switching provider in-process would silently reuse the first
model's configuration.

Usage:
    python3 run_model_comparison.py                      # all models
    python3 run_model_comparison.py --models kimi-k3,anthropic/claude-opus-5
    python3 run_model_comparison.py --bench sa           # sa | aus | both
    python3 run_model_comparison.py --dry-run            # show the plan, no calls
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "legal_graph.db")
BENCHES = {
    "sa": os.path.join(HERE, "sa_law_benchmark.json"),
    "aus": os.path.join(HERE, "australian_law_benchmark.json"),
}

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"

# provider: "openrouter" bills per token; "ollama" runs on Ollama Cloud, which is
# included in the account plan, so its marginal cost to us is zero. Both are
# PRICED at the OpenRouter rate for the equivalent model id — otherwise the cost
# column would just read "$0" for every open-weights model and compare nothing.
#
# params: published parameter count (total-active for MoE). Proprietary models do
# not publish one and get None — an honest blank, not a guess.
#
# tier: "core" runs by default. "extra" needs --all and is all OpenRouter spend;
# these are the expensive frontier models we do not need a datapoint from to
# answer the question the benchmark is asking.
MODELS = [
    # id used to execute            provider    openrouter id for pricing        params     tier
    # ── open weights on Ollama Cloud — included in plan, $0 marginal ──
    # kimi-k3 is on Ollama Cloud but is NOT in the included plan — it bills as
    # "extra usage" and returns HTTP 200 with an error body when that balance is
    # empty. Left out of core so it cannot silently cost money.
    ("kimi-k3",                     "ollama", "moonshotai/kimi-k3",               "1T-A32B",   "extra"),
    ("glm-5.2",                     "ollama", "z-ai/glm-5.2",                     "355B-A32B", "core"),
    ("deepseek-v4-flash:0731",      "ollama", "deepseek/deepseek-v4-flash-0731",  "106B-A12B", "core"),
    ("minimax-m3",                  "ollama", "minimax/minimax-m3",               "230B-A10B", "core"),
    ("nemotron-3-ultra",            "ollama", "nvidia/nemotron-3-ultra-550b-a55b","550B-A55B", "core"),
    ("qwen3.5:397b",                "ollama", "qwen/qwen3.5-397b-a17b",           "397B-A17B", "core"),
    ("gpt-oss:120b",                "ollama", "openai/gpt-oss-120b",              "120B-A5B",  "core"),
    # ── paid, kept deliberately small ──
    # the shipped production model — the number everything else is measured against
    ("meta-llama/llama-3.1-8b-instruct", "openrouter", "meta-llama/llama-3.1-8b-instruct", "8B", "core"),
    # cheapest credible frontier model ($0.10/M in) — is paying anything worth it?
    ("openai/gpt-5.6-luna",         "openrouter", "openai/gpt-5.6-luna",           None,       "core"),
    # comparable to the existing raw-LLM baselines already recorded in CLAUDE.md
    ("anthropic/claude-haiku-4.5",  "openrouter", "anthropic/claude-haiku-4.5",    None,       "core"),
    # one frontier ceiling anchor — if this does not beat the 8B, nothing will
    ("anthropic/claude-sonnet-5",   "openrouter", "anthropic/claude-sonnet-5",     None,       "core"),
    # ── --all only: expensive, low marginal information ──
    ("anthropic/claude-opus-5",     "openrouter", "anthropic/claude-opus-5",       None,       "extra"),
    ("openai/gpt-5.6-terra",        "openrouter", "openai/gpt-5.6-terra",          None,       "extra"),
    ("openai/gpt-5.6-sol",          "openrouter", "openai/gpt-5.6-sol",            None,       "extra"),
    ("x-ai/grok-4.5",               "openrouter", "x-ai/grok-4.5",                 None,       "extra"),
    ("google/gemini-3.6-flash",     "openrouter", "google/gemini-3.6-flash",       None,       "extra"),
    ("google/gemini-3.1-pro-preview", "openrouter", "google/gemini-3.1-pro-preview", None,     "extra"),
    ("meta/muse-spark-1.2",         "openrouter", "meta/muse-spark-1.2",           None,       "extra"),
]


def load_bench(path):
    return json.loads(re.sub(r"\s*//[^\n]*", "", open(path).read()))


# ─────────────────────────── worker (child process) ───────────────────────────

def worker(model: str, bench_keys):
    """Run the benchmarks for one model and emit a JSON result on stdout.

    Runs in a child process with env already configured by the parent.
    """
    os.environ["USE_ENTAILMENT"] = "1"
    os.environ.pop("KEYWORD_ONLY", None)

    from causal_graph import LegalCausalGraph
    from seed import seed_legal_priors
    import query as Q

    cg = LegalCausalGraph(db_path=DB_PATH)
    if cg.edge_count == 0:
        cg.seed(seed_legal_priors())
    try:
        from entailment import warm_corpus_cache
        warm_corpus_cache(cg)
    except Exception:
        pass

    Q.reset_usage()
    per_bench, failures = {}, []
    llm_questions = 0
    t_all = time.perf_counter()

    for key in bench_keys:
        items = load_bench(BENCHES[key])
        passed = 0
        for it in items:
            want = it["expected_outcome"]
            before = Q.LLM_USAGE["calls"]
            try:
                got = Q.query_legal_graph_no_explain(
                    it["question"], cg, model=model).get("outcome")
            except Exception as e:
                got = f"ERROR:{type(e).__name__}:{e}"
            if Q.LLM_USAGE["calls"] > before:
                llm_questions += 1
            if got == want:
                passed += 1
            else:
                failures.append({"id": it["id"], "want": want, "got": got,
                                 "q": it["question"][:90]})
        per_bench[key] = [passed, len(items)]

    print("@@RESULT@@" + json.dumps({
        "model": model,
        "per_bench": per_bench,
        "passed": sum(v[0] for v in per_bench.values()),
        "total": sum(v[1] for v in per_bench.values()),
        "usage": dict(Q.LLM_USAGE),
        "llm_questions": llm_questions,
        "seconds": round(time.perf_counter() - t_all, 1),
        "failures": failures,
    }))


# ─────────────────────────── parent ───────────────────────────

def fetch_pricing(or_key):
    """Live pricing + context length from OpenRouter. Never hardcode rates —
    they change, and a stale table turns the cost column into fiction."""
    import requests
    r = requests.get(OPENROUTER_MODELS_URL,
                     headers={"Authorization": f"Bearer {or_key}"}, timeout=30)
    r.raise_for_status()
    out = {}
    for m in r.json()["data"]:
        p = m.get("pricing") or {}
        out[m["id"]] = {
            "in": float(p.get("prompt") or 0.0),
            "out": float(p.get("completion") or 0.0),
            "ctx": m.get("context_length"),
        }
    return out


def run_one(model, provider, or_key, ollama_key, bench_keys, timeout):
    env = dict(os.environ)
    # Clear every backend, then enable exactly one. query.py picks the first
    # available in priority order, so a leftover key silently hijacks the run
    # and you get a table of one model measured 16 times.
    for k in ("OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "OLLAMA_API_KEY"):
        env.pop(k, None)
    if provider == "openrouter":
        env["OPENROUTER_API_KEY"] = or_key
        env["OPENROUTER_MODEL"] = model
    else:
        env["OLLAMA_API_KEY"] = ollama_key

    proc = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--worker", model,
         "--bench-keys", ",".join(bench_keys)],
        cwd=HERE, env=env, capture_output=True, text=True, timeout=timeout,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("@@RESULT@@"):
            return json.loads(line[len("@@RESULT@@"):])
    return {"model": model, "error": (proc.stderr or proc.stdout)[-600:]}


def fmt_cost(c):
    if c is None:
        return "—"
    if c == 0:
        return "$0"
    return f"${c:.4f}" if c < 1 else f"${c:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    ap.add_argument("--bench-keys")
    ap.add_argument("--models", help="comma-separated subset of model ids")
    ap.add_argument("--bench", default="both", choices=["sa", "aus", "both"])
    ap.add_argument("--all", action="store_true",
                    help="also run the 'extra' tier (expensive OpenRouter models)")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "model_comparison.json"))
    a = ap.parse_args()

    if a.worker:
        worker(a.worker, a.bench_keys.split(","))
        return

    bench_keys = ["sa", "aus"] if a.bench == "both" else [a.bench]
    models = [m for m in MODELS if a.all or m[4] == "core"]
    if a.models:
        wanted = {m.strip() for m in a.models.split(",")}
        models = [m for m in MODELS if m[0] in wanted]
        missing = wanted - {m[0] for m in models}
        if missing:
            sys.exit(f"unknown model ids: {sorted(missing)}")

    or_key = os.environ.get("OPENROUTER_API_KEY", "")
    ollama_key = os.environ.get("OLLAMA_API_KEY", "")
    if not or_key:
        sys.exit("OPENROUTER_API_KEY must be set (needed for pricing even in "
                 "Ollama-only runs)")
    if any(m[1] == "ollama" for m in models) and not ollama_key:
        sys.exit("OLLAMA_API_KEY must be set for the open-weights models")

    pricing = fetch_pricing(or_key)
    n_q = sum(len(load_bench(BENCHES[k])) for k in bench_keys)
    n_paid = sum(1 for m in models if m[1] == "openrouter")
    print(f"{len(models)} models x {n_q} questions ({'+'.join(bench_keys)}) — "
          f"{len(models)-n_paid} on Ollama Cloud (included), {n_paid} billed\n")

    if a.dry_run:
        for mid, prov, price_id, params, tier in models:
            p = pricing.get(price_id, {})
            print(f"  {mid:38s} {prov:11s} ctx={p.get('ctx')} "
                  f"in=${p.get('in',0)*1e6:.2f}/M out=${p.get('out',0)*1e6:.2f}/M")
        return

    results = []
    for i, (mid, prov, price_id, params, tier) in enumerate(models, 1):
        print(f"[{i}/{len(models)}] {mid} via {prov} ... ", end="", flush=True)
        t = time.perf_counter()
        try:
            r = run_one(mid, prov, or_key, ollama_key, bench_keys, a.timeout)
        except subprocess.TimeoutExpired:
            r = {"model": mid, "error": f"timeout after {a.timeout}s"}
        r.update(provider=prov, price_id=price_id, params=params)

        p = pricing.get(price_id, {})
        r["ctx"] = p.get("ctx")
        u = r.get("usage")
        r["cost"] = (u["prompt_tokens"] * p.get("in", 0.0)
                     + u["completion_tokens"] * p.get("out", 0.0)) if u else None

        # A dead backend does not look dead in a score. When the LLM call fails
        # the pipeline falls through to outside_scope, which is the right answer
        # for a third of these questions, so a model that answered NOTHING still
        # posts a plausible number. Refuse to report it.
        if u and "error" not in r:
            if u.get("errors"):
                r["error"] = (f"{u['errors']} backend errors — score is not a "
                              f"measurement of this model. last: {u.get('last_error')}")
            elif u["calls"] == 0:
                r["error"] = ("0 LLM calls — every question resolved on the "
                              "keyword pre-pass, so this measures the graph, "
                              "not the model")

        if "error" in r:
            print(f"ERROR ({time.perf_counter()-t:.0f}s)")
            print("     " + r["error"].replace("\n", "\n     ")[:400])
        else:
            print(f"{r['passed']}/{r['total']}  {fmt_cost(r['cost'])}  "
                  f"{r['seconds']}s  ({r['llm_questions']} q hit the LLM)")
        results.append(r)

    json.dump(results, open(a.out, "w"), indent=2)

    ok = [r for r in results if "error" not in r]
    ok.sort(key=lambda r: (-r["passed"], r["cost"] if r["cost"] is not None else 9e9))

    def ctx(r):
        return f"{r['ctx']//1000}K" if r.get("ctx") else "—"

    # Two cost columns on purpose. "Cost" is the run priced at published API
    # rates so models are comparable; "Billed" is what it actually cost us,
    # which is $0 for anything on the Ollama Cloud plan.
    print("\n| Model | Score | Params | Context | Cost @ API rates | Billed | LLM qs |")
    print("|---|---|---|---|---|---|---|")
    for r in ok:
        pct = 100.0 * r["passed"] / r["total"]
        billed = fmt_cost(r["cost"]) if r["provider"] == "openrouter" else "included"
        print(f"| {r['model']} | {r['passed']}/{r['total']} ({pct:.0f}%) | "
              f"{r['params'] or '—'} | {ctx(r)} | {fmt_cost(r['cost'])} | "
              f"{billed} | {r['llm_questions']} |")

    spend = sum(r["cost"] or 0 for r in ok if r["provider"] == "openrouter")
    print(f"\nactually billed this run: {fmt_cost(spend)}")

    bad = [r for r in results if "error" in r]
    if bad:
        print("\nfailed to run: " + ", ".join(r["model"] for r in bad))
    print(f"\nfull results + per-question failures -> {a.out}")


if __name__ == "__main__":
    main()
