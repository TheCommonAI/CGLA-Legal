"""Benchmark runner for CGLA-Legal.

Runs every question in benchmark.json through the query pipeline and reports
per-domain pass/fail rates.

Usage:
    python3 run_benchmark.py                  # full run
    python3 run_benchmark.py --domain tenancy # one domain only
    python3 run_benchmark.py --fail-only      # print failures only
    python3 run_benchmark.py --ids T001,U002  # specific IDs
"""

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict

# ── bootstrap the app's graph ────────────────────────────────────────────────
DB_PATH = os.path.join(os.path.dirname(__file__), "legal_graph.db")
MODEL   = os.environ.get("LLM_MODEL", "qwen2.5-coder:7b")

# Allow --model override before imports so the module picks up the right env
import sys as _sys
for _i, _a in enumerate(_sys.argv):
    if _a == "--model" and _i + 1 < len(_sys.argv):
        MODEL = _sys.argv[_i + 1]
        break

from causal_graph import LegalCausalGraph
from seed import seed_legal_priors
from query import query_legal_graph_no_explain

_cg = LegalCausalGraph(db_path=DB_PATH)
if _cg.edge_count == 0:
    _cg.seed(seed_legal_priors())

# ── load benchmark ────────────────────────────────────────────────────────────
def load_benchmark(path: str) -> list:
    raw = open(path).read()
    cleaned = re.sub(r'\s*//[^\n]*', '', raw)
    return json.loads(cleaned)

# ── ANSI colours ─────────────────────────────────────────────────────────────
GREEN  = "\033[32m"
RED    = "\033[31m"
YELLOW = "\033[33m"
RESET  = "\033[0m"
BOLD   = "\033[1m"
DIM    = "\033[2m"

def colour(text: str, code: str) -> str:
    if not sys.stdout.isatty():
        return text
    return code + text + RESET

# ── run one item ──────────────────────────────────────────────────────────────
def run_item(item: dict, model: str = MODEL, classifier_only: bool = False,
             entailment: bool = False) -> dict:
    t0 = time.time()
    try:
        if entailment:
            # Knowledge-grounded entailment path — no keyword pre-pass.
            from entailment import extract_facts_entailment
            from query import _call_llm, _compute_legal_arithmetic
            from datetime import date

            def _llm(prompt, json_mode=False):
                return _call_llm(prompt, model=model, json_mode=json_mode)

            structured = extract_facts_entailment(
                item["question"], _cg, call_llm_fn=_llm, model=model,
            )
            if not structured or not structured.get("facts"):
                result = {"outcome": "outside_scope"}
            else:
                facts = structured["facts"]
                nc = structured.get("numeric_context") or {}
                _compute_legal_arithmetic(facts, nc)
                bfs = _cg.traverse_causal_chain(
                    facts=facts, jurisdiction=structured["jurisdiction"],
                    as_of=date.today().isoformat(), min_confidence=0.2,
                )
                if bfs["outcomes"]:
                    from query import _select_best_outcome
                    result = {"outcome": _select_best_outcome(bfs["outcomes"], item["question"], facts),
                              "jurisdiction": structured["jurisdiction"]}
                else:
                    result = {"outcome": "outside_scope"}
        elif classifier_only:
            # Skip keyword pre-pass — force the constrained classifier path.
            # Used to measure classifier accuracy independently of keywords.
            from classifier import classify_facts_constrained
            from query import _call_llm, _compute_legal_arithmetic, OUT_OF_SCOPE_MESSAGE
            from datetime import date

            def _llm(prompt, json_mode=False):
                return _call_llm(prompt, model=model, json_mode=json_mode)

            structured = classify_facts_constrained(
                item["question"], _cg, arithmetic_facts={}, model=model, call_llm_fn=_llm
            )
            if not structured or not structured.get("facts"):
                result = {"outcome": "outside_scope"}
            else:
                facts = structured["facts"]
                nc = structured.get("numeric_context") or {}
                computed = _compute_legal_arithmetic(facts, nc)
                bfs = _cg.traverse_causal_chain(
                    facts=facts, jurisdiction=structured["jurisdiction"],
                    as_of=date.today().isoformat(), min_confidence=0.2,
                )
                if bfs["outcomes"]:
                    result = {"outcome": bfs["outcomes"][0], "jurisdiction": structured["jurisdiction"]}
                else:
                    result = {"outcome": "outside_scope"}
        else:
            result = query_legal_graph_no_explain(item["question"], _cg, model=model)
    except Exception as e:
        return {
            "id":         item["id"],
            "domain":     item["domain"],
            "pass":       False,
            "error":      str(e),
            "got":        "ERROR",
            "expected":   item["expected_outcome"],
            "elapsed_ms": int((time.time() - t0) * 1000),
        }

    got      = result.get("outcome", "outside_scope")
    expected = item["expected_outcome"]
    passed   = got == expected

    return {
        "id":              item["id"],
        "domain":          item["domain"],
        "question":        item["question"],
        "pass":            passed,
        "got":             got,
        "expected":        expected,
        "got_jurisdiction": result.get("jurisdiction"),
        "exp_jurisdiction": item.get("expected_jurisdiction"),
        "notes":           item.get("notes", ""),
        "elapsed_ms":      int((time.time() - t0) * 1000),
    }

# ── report ────────────────────────────────────────────────────────────────────
def print_report(results: list, fail_only: bool = False) -> None:
    total  = len(results)
    passed = sum(1 for r in results if r["pass"])
    failed = total - passed

    # Per-domain breakdown
    by_domain: dict = defaultdict(lambda: {"pass": 0, "fail": 0, "items": []})
    for r in results:
        d = r["domain"]
        by_domain[d]["items"].append(r)
        if r["pass"]:
            by_domain[d]["pass"] += 1
        else:
            by_domain[d]["fail"] += 1

    print()
    print(colour("═" * 60, BOLD))
    print(colour(f"  CGLA-Legal Benchmark  —  {passed}/{total} passed", BOLD))
    print(colour("═" * 60, BOLD))

    # Domain table
    print()
    print(colour(f"  {'Domain':<28}  {'Pass':>4}  {'Fail':>4}  {'Rate':>6}", DIM))
    print(colour("  " + "─" * 52, DIM))
    for domain, stats in sorted(by_domain.items()):
        p = stats["pass"]
        f = stats["fail"]
        rate = p / (p + f) * 100
        rate_str = f"{rate:5.0f}%"
        rate_col = GREEN if rate == 100 else (YELLOW if rate >= 50 else RED)
        print(f"  {domain:<28}  {colour(str(p), GREEN):>4}  {colour(str(f), RED) if f else '   0':>4}  {colour(rate_str, rate_col):>6}")

    print()
    print(colour("─" * 60, DIM))

    # Individual failures (always shown) + passes (if not fail_only)
    for r in results:
        if r["pass"] and fail_only:
            continue
        tick = colour("✓", GREEN) if r["pass"] else colour("✗", RED)
        status = colour("PASS", GREEN) if r["pass"] else colour("FAIL", RED)
        print(f"\n  {tick} [{r['id']}] {status}  {r['elapsed_ms']}ms")
        print(f"    Q: {r.get('question', '')[:80]}")
        if not r["pass"]:
            print(colour(f"    Expected: {r['expected']}", GREEN))
            print(colour(f"    Got:      {r['got']}", RED))
            if r.get("notes"):
                print(colour(f"    Notes:    {r['notes']}", DIM))

    print()
    print(colour("═" * 60, BOLD))
    total_time = sum(r["elapsed_ms"] for r in results)
    summary_col = GREEN if failed == 0 else (YELLOW if passed / total >= 0.8 else RED)
    print(colour(f"  {passed} passed · {failed} failed · {total_time}ms total", summary_col))
    print(colour("═" * 60, BOLD))
    print()


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="CGLA-Legal benchmark runner")
    parser.add_argument("--domain",    help="Filter to one domain (substring match)")
    parser.add_argument("--ids",       help="Comma-separated list of IDs to run (e.g. T001,U002)")
    parser.add_argument("--fail-only", action="store_true", help="Only print failures in detail")
    parser.add_argument("--model",           help="LLM model override (e.g. anthropic/claude-haiku-4.5 for OpenRouter)", default=MODEL)
    parser.add_argument("--classifier-only", action="store_true", help="Skip keyword pre-pass, force constrained classifier path")
    parser.add_argument("--entailment", action="store_true", help="Skip keyword pre-pass, use knowledge-grounded entailment extractor")
    parser.add_argument("--file", default="benchmark.json", help="Benchmark JSON file to run (default: benchmark.json)")
    parser.add_argument("--embeddings", action="store_true",
                        help="Use the sentence-transformers retrieval path. This is a DEV "
                             "accelerator only — the production slim image has no "
                             "sentence-transformers, so leave this off to measure what "
                             "production actually does.")
    args = parser.parse_args()

    # Default to the PRODUCTION retrieval path.
    #
    # This used to inherit whatever the dev machine had installed, which meant the
    # canonical benchmark silently measured a config that does not ship. E008 read
    # 94/94 locally while failing in production for exactly that reason: the dev box
    # had sentence-transformers, the Railway image does not, and the two retrieval
    # backends disagreed. A benchmark that flatters the dev box is worse than none.
    if not args.embeddings:
        os.environ["ENTAILMENT_NO_EMBEDDINGS"] = "1"
    print(f"  retrieval: {'embeddings (DEV ONLY)' if args.embeddings else 'LLM router (production)'}")

    benchmark_path = os.path.join(os.path.dirname(__file__), args.file)
    items = load_benchmark(benchmark_path)

    # Apply filters
    if args.domain:
        items = [i for i in items if args.domain.lower() in i["domain"].lower()]
    if args.ids:
        wanted = {x.strip().upper() for x in args.ids.split(",")}
        items  = [i for i in items if i["id"].upper() in wanted]

    if not items:
        print("No benchmark items matched the given filters.")
        sys.exit(1)

    active_model = args.model or MODEL
    classifier_only = getattr(args, "classifier_only", False)
    entailment = getattr(args, "entailment", False)
    mode_label = "entailment" if entailment else ("classifier-only" if classifier_only else "keyword+classifier")
    print(f"\n  Running {len(items)} benchmark items  model: {active_model}  mode: {mode_label}")

    results = []
    for item in items:
        sys.stdout.write(f"  [{item['id']}] {item['question'][:55]:<55} ")
        sys.stdout.flush()
        r = run_item(item, model=active_model, classifier_only=classifier_only, entailment=entailment)
        tick = colour("✓", GREEN) if r["pass"] else colour("✗", RED)
        print(f"{tick}  {r['elapsed_ms']}ms")
        results.append(r)

    print_report(results, fail_only=args.fail_only)

    # Exit code: 0 if all passed, 1 if any failed
    sys.exit(0 if all(r["pass"] for r in results) else 1)


if __name__ == "__main__":
    main()
