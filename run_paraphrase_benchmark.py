#!/usr/bin/env python3
"""Generalisation benchmark — can the system find legal content it already has
when the question is worded the way a real person would word it?

run_benchmark.py measures the keyword cache against questions written to suit
the keyword cache. This measures the thing that actually matters, and it is the
number to quote when claiming accuracy.

Usage:
    python3 run_paraphrase_benchmark.py                    # current config
    python3 run_paraphrase_benchmark.py --mode keyword     # keyword pre-pass only
    python3 run_paraphrase_benchmark.py --mode entail      # entailment fallback on
    python3 run_paraphrase_benchmark.py --mode entail --no-embeddings
    python3 run_paraphrase_benchmark.py --compare          # all modes, side by side
    python3 run_paraphrase_benchmark.py --model kimi-k2.7-code:cloud
    python3 run_paraphrase_benchmark.py --fail-only
"""
import argparse
import json
import os
import re
import sys
import time
from datetime import datetime

BENCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paraphrase_benchmark.json")
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "legal_graph.db")


def load(path=BENCH):
    raw = open(path).read()
    return json.loads(re.sub(r"\s*//[^\n]*", "", raw))


def run_mode(items, mode, model, fail_only=False, quiet=False):
    """Run the suite under one configuration. Reloads modules so the env flags
    that are read at import time take effect."""
    if mode == "keyword":
        os.environ["USE_ENTAILMENT"] = "0"
        os.environ["KEYWORD_ONLY"] = "1"
    elif mode == "entail":
        os.environ["USE_ENTAILMENT"] = "1"
        os.environ.pop("KEYWORD_ONLY", None)
    else:  # classifier
        os.environ["USE_ENTAILMENT"] = "0"
        os.environ.pop("KEYWORD_ONLY", None)

    for m in ("query", "entailment", "classifier", "fact_library"):
        sys.modules.pop(m, None)

    from causal_graph import LegalCausalGraph
    from seed import seed_legal_priors
    from query import query_legal_graph_no_explain, _keyword_facts

    cg = LegalCausalGraph(db_path=DB_PATH)
    if cg.edge_count == 0:
        cg.seed(seed_legal_priors())

    if mode == "entail":
        try:
            from entailment import warm_corpus_cache
            warm_corpus_cache(cg)
        except Exception:
            pass

    rows, hits, oos_ok, oos_n = [], 0, 0, 0
    t_all = time.perf_counter()
    for it in items:
        want = it["expected_outcome"]
        is_oos = want == "outside_scope"
        t = time.perf_counter()
        try:
            if mode == "keyword":
                kw = _keyword_facts(it["question"])
                if kw and kw.get("facts"):
                    r = cg.traverse_causal_chain(kw["facts"], kw["jurisdiction"], min_confidence=0.2)
                    got = r["outcomes"][0] if r["outcomes"] else "outside_scope"
                else:
                    got = "outside_scope"
            else:
                got = query_legal_graph_no_explain(it["question"], cg, model=model).get("outcome")
        except Exception as e:
            got = f"ERROR:{type(e).__name__}"
        ms = (time.perf_counter() - t) * 1000

        ok = (got == want)
        hits += ok
        if is_oos:
            oos_n += 1
            oos_ok += ok
        rows.append((it["id"], ok, want, got, ms, it["question"]))

    total_s = time.perf_counter() - t_all

    if not quiet:
        for pid, ok, want, got, ms, q in rows:
            if fail_only and ok:
                continue
            print(f"  {'PASS' if ok else 'FAIL'} [{pid}] {ms:6.0f}ms  {q[:56]}")
            if not ok:
                print(f"       want={want}")
                print(f"       got ={got}")

    n = len(items)
    in_scope_n = n - oos_n
    in_scope_ok = hits - oos_ok
    return {
        "mode": mode, "total": n, "passed": hits,
        "in_scope": (in_scope_ok, in_scope_n),
        "out_of_scope": (oos_ok, oos_n),
        "seconds": total_s,
    }


HISTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark_history.jsonl")


def _git_sha() -> str:
    try:
        import subprocess
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


def log_result(r, model: str, embeddings: bool, note: str = "") -> None:
    """Append one run to benchmark_history.jsonl for tracking over time.

    Records the config alongside the score, because a number is meaningless
    without it — the same code scores 35/46 or 37/46 depending only on whether
    embeddings were available, and 22/46 on the keyword path.
    """
    io, inn = r["in_scope"]
    oo, on = r["out_of_scope"]
    row = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "git": _git_sha(),
        "mode": r["mode"],
        "model": model,
        "embeddings": embeddings,
        "overall": f"{r['passed']}/{r['total']}",
        "recall": f"{io}/{inn}",
        "out_of_scope": f"{oo}/{on}",
        "seconds": round(r["seconds"], 1),
        "note": note,
    }
    with open(HISTORY, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"  logged → {os.path.basename(HISTORY)}")


def show_history(limit: int = 20) -> None:
    if not os.path.exists(HISTORY):
        print("  no history yet — run with --log to start tracking")
        return
    rows = [json.loads(l) for l in open(HISTORY) if l.strip()]
    print(f"\n  {'date':17s} {'git':9s} {'mode':11s} {'recall':8s} {'oos':6s} {'model':28s} note")
    print("  " + "-" * 100)
    for r in rows[-limit:]:
        print(f"  {r['date'][:16]:17s} {r['git']:9s} {r['mode']:11s} "
              f"{r['recall']:8s} {r['out_of_scope']:6s} {r['model'][:28]:28s} {r.get('note','')}")
    print()


def summarise(r):
    io, inn = r["in_scope"]
    oo, on = r["out_of_scope"]
    pct = 100 * r["passed"] / r["total"] if r["total"] else 0
    return (f"  {r['mode']:12s} {r['passed']:3d}/{r['total']:<3d} ({pct:5.1f}%)   "
            f"recall {io}/{inn}   no-false-positive {oo}/{on}   {r['seconds']:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["keyword", "classifier", "entail"], default=None)
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL", "kimi-k2.7-code:cloud"))
    ap.add_argument("--compare", action="store_true", help="run every mode side by side")
    ap.add_argument("--fail-only", action="store_true")
    ap.add_argument("--no-embeddings", action="store_true",
                    help="(default; kept for back-compat) simulate the slim production image")
    ap.add_argument("--embeddings", action="store_true",
                    help="DEV ONLY — use sentence-transformers retrieval. The production "
                         "slim image has no sentence-transformers, so a number measured "
                         "with this on is not a production number.")
    ap.add_argument("--log", action="store_true",
                    help="append the result to benchmark_history.jsonl")
    ap.add_argument("--note", default="", help="label for this run in the history log")
    ap.add_argument("--history", action="store_true",
                    help="show tracked results over time and exit")
    args = ap.parse_args()

    # Default to the PRODUCTION retrieval path. Defaulting to whatever the dev box
    # happens to have installed is how the canonical benchmark came to read 94/94
    # while production sat at 93/94 — see run_benchmark.py.
    if not args.embeddings:
        os.environ["ENTAILMENT_NO_EMBEDDINGS"] = "1"

    if args.history:
        show_history()
        return 0

    items = load()
    print(f"\nParaphrase benchmark — {len(items)} questions, model={args.model}")
    print("=" * 78)

    modes = ["keyword", "classifier", "entail"] if args.compare else [args.mode or "entail"]
    results = []
    for m in modes:
        print(f"\n── {m} " + "─" * (72 - len(m)))
        results.append(run_mode(items, m, args.model,
                                fail_only=args.fail_only, quiet=args.compare))

    print("\n" + "=" * 78)
    print("  SUMMARY   (recall = in-scope found; no-false-positive = out-of-scope refused)")
    print("=" * 78)
    for r in results:
        print(summarise(r))
    print()

    if args.log:
        for r in results:
            log_result(r, args.model, args.embeddings, args.note)
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
