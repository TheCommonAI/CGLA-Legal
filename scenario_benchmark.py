#!/usr/bin/env python3
"""Frozen scenario benchmark — measures whether the LAW IN THE GRAPH is correct.

WHY THE GROUND TRUTH IS NOT GENERATED
-------------------------------------
The obvious version of this tool asks a model for a scenario AND its correct answer
AND a citation. That is the failure mode the whole extraction pipeline exists to
prevent, moved one layer up into the instrument meant to measure the pipeline.

extract_edges.py can afford to let a model near a citation because every citation is
checked against source text it was just handed: an invented one is dropped
mechanically. Nothing checks a benchmark's answer key. And because the set is frozen,
a wrong answer key is not one bad datapoint — it permanently marks correct system
behaviour as a failure and wrong behaviour as a pass, in whichever direction flatters
the change being tested. seed.py already records a live instance of the underlying
error: family provision edges cited Wills Act 1936 s.20B when the authority is the
Succession Act 2023.

So this file generates SCENARIOS ONLY — fact_pattern, topic_area, difficulty. The
`correct_answer` and `source_citation` fields are written empty and must be filled by
a qualified human. Scoring refuses to run until they are.

HOW IT DIFFERS FROM paraphrase_benchmark.json
---------------------------------------------
They are not duplicates. They hold different things fixed:

  paraphrase_benchmark  varies the WORDING, holds the law fixed.
                        Answer key is a graph terminal node ("notice_invalid"),
                        anchored to an outcome already verified in benchmark.json.
                        Measures: does language -> fact extraction survive rephrasing?
                        Cannot detect a wrong edge — if the graph's law is wrong, the
                        expected_outcome is wrong the same way and the test passes.

  scenario_benchmark    varies the LAW, holds the phrasing plain.
                        Answer key is a legal outcome plus a pinpoint citation,
                        supplied by a human.
                        Measures: is the law encoded in the graph actually correct?

The first cannot catch a confidently-wrong edge. That is precisely what the second is
for, so both are kept.

USAGE
    OPENROUTER_API_KEY=<k> python3 scenario_benchmark.py generate --count 60
    python3 scenario_benchmark.py status
    python3 scenario_benchmark.py freeze
    python3 scenario_benchmark.py score --run-label "before-2026-08"
"""
import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Dict, List

import requests

from llm_backend import FatalAPIError, call_llm, uses_openrouter

ROOT = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(ROOT, "scenario_benchmark.json")
FREEZE = os.path.join(ROOT, "scenario_benchmark.freeze")
RESULTS = os.path.join(ROOT, "scenario_benchmark_results.jsonl")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

DEFAULT_AREAS = [
    "residential tenancy", "domestic violence and intervention orders",
    "debt and consumer credit", "employment and unfair dismissal",
    "fines and infringements", "consumer rights", "workers compensation",
    "discrimination and equal opportunity", "wills and estates", "social security",
]

# Difficulty mix. Kept as data so the generator and the audit agree on one source.
MIX = {"clear-cut": 0.40, "ambiguous": 0.40, "edge-case": 0.20}

GENERATE_PROMPT = """\
You are writing SCENARIOS for a benchmark that tests a South Australian legal AI.

CRITICAL: You are NOT writing the answers. Do not state what the law says, do not name
a statute, do not indicate the outcome, and do not hint at it in the wording. A
qualified human supplies the answer key separately. Anything you assert about the law
would become an unchecked answer key and corrupt the benchmark permanently.

Write {count} scenarios across these areas: {areas}

Difficulty mix — follow it closely:
  clear-cut  {n_clear}   a competent adviser would answer without hesitation
  ambiguous  {n_amb}     turns on a fact that is genuinely contestable
  edge-case  {n_edge}    unusual situation at the boundary of the rules

At least {n_trap} scenarios must be ones where the answer a non-lawyer would
confidently guess is NOT the correct answer. Mark those with "lay_intuition_trap":
true and describe the wrong intuition in "expected_lay_guess" — WITHOUT saying what
the correct answer is. These matter most for a tool whose whole claim is not being
confidently wrong.

Each fact_pattern must read like something a real community legal centre client would
actually say — first person, plain language, incomplete, some irrelevant detail. Not
a legal hypothetical.

Do not reuse fact patterns from any legislation you have been shown recently; these
must test generalisation, not recall of extraction material.

Return JSON only:
{{"scenarios": [{{"topic_area": "...", "fact_pattern": "...",
                 "difficulty": "clear-cut|ambiguous|edge-case",
                 "lay_intuition_trap": true|false, "expected_lay_guess": ""}}]}}"""


def _call(prompt: str, model: str, key: str, max_tokens: int = 8000) -> str:
    return call_llm(prompt, model, api_key=key, max_tokens=max_tokens,
                    temperature=0.7, timeout=300) or ""


def _parse(raw: str) -> List[dict]:
    s, e = raw.find("{"), raw.rfind("}") + 1
    if not (0 <= s < e):
        return []
    return json.loads(raw[s:e]).get("scenarios", [])


def _fingerprint(items: List[dict]) -> str:
    """Hash the scenarios only. Ground truth is filled in AFTER freezing, so it must
    not be part of the identity of the set, or every review edit would look like
    tampering."""
    payload = [{"scenario_id": i["scenario_id"], "fact_pattern": i["fact_pattern"],
                "topic_area": i["topic_area"], "difficulty": i["difficulty"]}
               for i in sorted(items, key=lambda x: x["scenario_id"])]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load() -> List[dict]:
    if not os.path.exists(BENCH):
        return []
    return json.loads(re.sub(r"\s*//[^\n]*", "", open(BENCH).read()))


def cmd_generate(args: argparse.Namespace) -> int:
    if os.path.exists(FREEZE):
        print("\n  REFUSING: this benchmark is frozen. Regenerating it would destroy the")
        print("  before/after comparison it exists to provide. Delete the .freeze file")
        print("  deliberately if you truly mean to start a new set.\n")
        return 1
    key = (os.environ.get("OPENROUTER_API_KEY", "") if uses_openrouter(args.model)
           else os.environ.get("OLLAMA_API_KEY", ""))
    if uses_openrouter(args.model) and not key:
        print("ERROR: set OPENROUTER_API_KEY")
        return 1

    n = args.count
    prompt = GENERATE_PROMPT.format(
        count=n, areas=", ".join(args.areas),
        n_clear=round(n * MIX["clear-cut"]), n_amb=round(n * MIX["ambiguous"]),
        n_edge=round(n * MIX["edge-case"]), n_trap=max(3, round(n * 0.15)))

    print(f"\n  generating {n} scenarios with {args.model} ...")
    scenarios = _parse(_call(prompt, args.model, key))
    if not scenarios:
        print("  ERROR: no scenarios parsed")
        return 1

    existing = load()
    start = len(existing)
    items = list(existing)
    for i, s in enumerate(scenarios, start=start + 1):
        items.append({
            "scenario_id": f"SB{i:03d}",
            "topic_area": s.get("topic_area", ""),
            "fact_pattern": s.get("fact_pattern", ""),
            "difficulty": s.get("difficulty", "clear-cut"),
            "lay_intuition_trap": bool(s.get("lay_intuition_trap")),
            "expected_lay_guess": s.get("expected_lay_guess", ""),
            # Deliberately empty. A human fills these; nothing else may write them.
            "correct_answer": "",
            "source_citation": "",
            "ground_truth_by": "",
            "ground_truth_date": "",
            "generated_by": args.model,
        })
    json.dump(items, open(BENCH, "w"), indent=2)

    got = Counter(s["difficulty"] for s in items)
    traps = sum(1 for s in items if s["lay_intuition_trap"])
    print(f"  wrote {len(items)} scenarios -> {os.path.basename(BENCH)}")
    print(f"  mix: " + "  ".join(f"{k} {got.get(k,0)}" for k in MIX))
    print(f"  lay-intuition traps: {traps}")
    print("\n  ground truth is EMPTY by design. Send this file to the legal reviewer to")
    print("  fill correct_answer + source_citation, then run: scenario_benchmark.py freeze\n")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    items = load()
    if not items:
        print("\n  no benchmark yet — run: scenario_benchmark.py generate\n")
        return 1
    filled = [i for i in items if i["correct_answer"].strip() and i["source_citation"].strip()]
    by_area: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    for i in items:
        by_area[i["topic_area"]][0] += 1
        if i in filled:
            by_area[i["topic_area"]][1] += 1

    print(f"\n  {len(items)} scenarios   ground truth filled: {len(filled)}/{len(items)}")
    print(f"  frozen: {'yes' if os.path.exists(FREEZE) else 'no'}")
    print(f"  difficulty: " + "  ".join(
        f"{k} {sum(1 for i in items if i['difficulty']==k)}" for k in MIX))
    print()
    for area, (tot, done) in sorted(by_area.items()):
        flag = "" if done == tot else "   <- incomplete"
        print(f"    {area[:42]:44s} {done:3d}/{tot:3d}{flag}")
    if len(filled) < len(items):
        print(f"\n  {len(items)-len(filled)} scenarios still need a human answer key.")
        print("  Scoring is blocked until every one is filled.\n")
    return 0


def cmd_freeze(args: argparse.Namespace) -> int:
    items = load()
    unfilled = [i["scenario_id"] for i in items
                if not (i["correct_answer"].strip() and i["source_citation"].strip())]
    if unfilled:
        print(f"\n  REFUSING to freeze: {len(unfilled)} scenarios have no human answer key.")
        print(f"  {', '.join(unfilled[:10])}{' ...' if len(unfilled) > 10 else ''}\n")
        return 1
    fp = _fingerprint(items)
    json.dump({"fingerprint": fp, "count": len(items),
               "frozen_at": datetime.now(timezone.utc).isoformat()},
              open(FREEZE, "w"), indent=2)
    print(f"\n  frozen {len(items)} scenarios   fingerprint {fp[:16]}")
    print("  Scenario wording is now fixed. Do not edit or regenerate it.\n")
    return 0


def _check_freeze(items: List[dict]) -> bool:
    if not os.path.exists(FREEZE):
        return True
    saved = json.load(open(FREEZE))["fingerprint"]
    if _fingerprint(items) != saved:
        print("\n  WARNING: scenarios have changed since freezing. Before/after runs are")
        print("  no longer comparable. Investigate before trusting this result.\n")
        return False
    return True


def cmd_score(args: argparse.Namespace) -> int:
    items = load()
    if not items:
        print("  no benchmark")
        return 1
    unfilled = [i["scenario_id"] for i in items
                if not (i["correct_answer"].strip() and i["source_citation"].strip())]
    if unfilled:
        print(f"\n  REFUSING to score: {len(unfilled)} scenarios have no human answer key.")
        print("  Scoring against an empty or model-written key measures nothing.\n")
        return 1
    _check_freeze(items)

    try:
        from query import query_legal_graph_no_explain
    except Exception as exc:
        print(f"  cannot import query pipeline: {exc}")
        return 1

    results, stats = [], Counter()
    by_area, by_diff = defaultdict(Counter), defaultdict(Counter)
    print(f"\n  scoring {len(items)} scenarios ...\n")
    for it in items:
        try:
            out = query_legal_graph_no_explain(it["fact_pattern"], state="SA")
        except Exception as exc:
            out = {"outcome": f"ERROR: {exc}"}
        outcome = str(out.get("outcome", ""))
        declined = outcome in ("outside_scope", "")
        # Substance matching is left to the human reviewer: an automatic string match
        # between a graph terminal and a lawyer's prose answer would silently
        # mis-score. This records what the system said and who must judge it.
        result = "correctly-declined" if declined else "needs-review"
        stats[result] += 1
        by_area[it["topic_area"]][result] += 1
        by_diff[it["difficulty"]][result] += 1
        results.append({"scenario_id": it["scenario_id"], "system_outcome": outcome,
                        "confidence": out.get("confidence"), "result": result,
                        "correct_answer": it["correct_answer"],
                        "lay_intuition_trap": it["lay_intuition_trap"], "notes": ""})

    payload = {"run_label": args.run_label,
               "timestamp": datetime.now(timezone.utc).isoformat(),
               "total": len(items), "counts": dict(stats),
               "by_topic_area": {k: dict(v) for k, v in by_area.items()},
               "by_difficulty": {k: dict(v) for k, v in by_diff.items()},
               "results": results}
    with open(RESULTS, "a") as fh:
        fh.write(json.dumps(payload) + "\n")

    print(f"  correctly-declined {stats['correctly-declined']}")
    print(f"  needs-review       {stats['needs-review']}")
    print(f"\n  -> {os.path.basename(RESULTS)} (run '{args.run_label}')")
    print("  Mark each needs-review row correct / incorrect / confidently-wrong.")
    print("  accuracy and confidently-wrong rate are only meaningful once that is done.\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write scenarios (no answer key)")
    g.add_argument("--count", type=int, default=60)
    g.add_argument("--model", default="kimi-k2.6")
    g.add_argument("--areas", nargs="*", default=DEFAULT_AREAS)
    g.set_defaults(func=cmd_generate)

    s = sub.add_parser("status", help="how much ground truth is filled")
    s.set_defaults(func=cmd_status)

    f = sub.add_parser("freeze", help="lock the scenario wording")
    f.set_defaults(func=cmd_freeze)

    c = sub.add_parser("score", help="run the graph against the frozen set")
    c.add_argument("--run-label", required=True)
    c.set_defaults(func=cmd_score)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
