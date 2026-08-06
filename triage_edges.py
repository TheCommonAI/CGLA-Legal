#!/usr/bin/env python3
"""Diff two independent extraction passes and split the result into review queues.

WHY A SECOND PASS AT ALL
------------------------
extract_edges.py already proves the model READ the provision: every proposed rule
carries a quote that is checked against the source text, so a fabricated citation
cannot survive. What that check cannot catch is a rule that is correctly quoted and
wrongly reasoned — the model reads s.61, quotes it accurately, and still draws the
wrong consequence from it.

Misreading is not detectable from a single pass, because nothing in the output
distinguishes a good reading from a bad one. It IS detectable from two independent
passes, because two readings that diverge tell you the provision is doing something
non-obvious. That is the only thing this file is for.

WHAT AGREEMENT IS AND IS NOT WORTH
----------------------------------
Two LLMs reading the same statute are correlated. They share pretraining, they share
the ambiguities of the drafting, and they fail together on provisions that are simply
hard. So AGREE is weak evidence of correctness and must never be read as "verified".

The number that actually measures this pipeline is CONFIDENTLY WRONG: proposals that
agreed across passes, carried high confidence, and still failed human review. That is
the rate at which the pipeline would have silently put bad law in front of a client.
It is recorded per topic area in extraction_metrics.jsonl and it is the only figure
here worth quoting in a writeup.

DISAGREEMENT BY OMISSION
------------------------
If pass A proposes a rule from s.61 and pass B proposes nothing from s.61, that is a
disagreement, not a missing datapoint. Prompt-level A/B comparison misses this because
it only ever looks at pairs. Unmatched proposals go to the priority queue.

USAGE
    python3 triage_edges.py                     # deterministic pairing only
    OPENROUTER_API_KEY=<k> python3 triage_edges.py --adjudicate
    python3 triage_edges.py --show priority
    python3 triage_edges.py --metrics
"""
import argparse
import difflib
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import requests

from llm_backend import FatalAPIError, call_llm, uses_openrouter

ROOT = os.path.dirname(os.path.abspath(__file__))
QUEUE_A = os.path.join(ROOT, "edge_queue_pass_a.json")
QUEUE_B = os.path.join(ROOT, "edge_queue_pass_b.json")
FAST = os.path.join(ROOT, "review_queue_fast.json")
PRIORITY = os.path.join(ROOT, "review_queue_priority.json")
METRICS = os.path.join(ROOT, "extraction_metrics.jsonl")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# A third model, different from both extraction passes. An adjudicator that shares a
# family with one of the passes will systematically side with it.
ADJUDICATOR = "qwen3.5:397b"

ADJUDICATE_PROMPT = """\
Two extractions of the SAME provision were made independently. Decide whether they
describe materially the same legal rule.

PROVISION: {act} {section} — {heading}

SOURCE TEXT QUOTED BY A:
"{quote_a}"

SOURCE TEXT QUOTED BY B:
"{quote_b}"

PASS A:  IF {cause_a}  THEN {effect_a}
PASS B:  IF {cause_b}  THEN {effect_b}

Rules:
- Wording differences are fine. Differences in SCOPE, EXCEPTIONS, or OUTCOME are not.
- If one is narrower than the other (applies in fewer situations), that is DISAGREE.
- If they reach different legal consequences, that is DISAGREE.
- Do NOT resolve a disagreement, blend the two, or split the difference. Report it.
- If unsure, answer DISAGREE. A false AGREE removes this node from close review.

Return JSON only:
{{"status": "AGREE" | "DISAGREE", "diff_summary": "one sentence"}}"""


def load(path: str) -> List[dict]:
    return json.load(open(path)) if os.path.exists(path) else []


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def pair_proposals(qa: List[dict], qb: List[dict]) -> Tuple[List[Tuple[dict, dict]],
                                                            List[dict], List[dict]]:
    """Match A-proposals to B-proposals within the same provision.

    Pairing is by effect + quote overlap rather than by order: the passes propose
    rules in whatever order they read them, and one pass often proposes fewer."""
    by_section_b: Dict[str, List[dict]] = defaultdict(list)
    for b in qb:
        by_section_b[(b.get("act", ""), b.get("section", ""))].append(b)

    pairs, only_a = [], []
    matched_b = set()
    for a in qa:
        candidates = by_section_b.get((a.get("act", ""), a.get("section", "")), [])
        best, best_score = None, 0.0
        for i, b in enumerate(candidates):
            if id(b) in matched_b:
                continue
            score = (similarity(a.get("effect", ""), b.get("effect", "")) * 0.6
                     + similarity(a.get("quote", "")[:200], b.get("quote", "")[:200]) * 0.4)
            if score > best_score:
                best, best_score = b, score
        # 0.45 keeps genuinely different rules from the same section apart while
        # tolerating the vocabulary variation the passes still produce.
        if best is not None and best_score >= 0.45:
            matched_b.add(id(best))
            pairs.append((a, best))
        else:
            only_a.append(a)
    only_b = [b for b in qb if id(b) not in matched_b]
    return pairs, only_a, only_b


def adjudicate(a: dict, b: dict, key: str, model: str) -> dict:
    prompt = ADJUDICATE_PROMPT.format(
        act=a.get("act", ""), section=a.get("section", ""), heading=a.get("heading", ""),
        quote_a=a.get("quote", "")[:600], quote_b=b.get("quote", "")[:600],
        cause_a=a.get("cause", ""), effect_a=a.get("effect", ""),
        cause_b=b.get("cause", ""), effect_b=b.get("effect", ""))
    try:
        raw = call_llm(prompt, model, api_key=key, max_tokens=400, temperature=0.0)
    except FatalAPIError:
        raise
    except Exception as exc:
        return {"status": "DISAGREE", "diff_summary": f"adjudicator error: {exc}"}
    if not raw:
        return {"status": "DISAGREE", "diff_summary": "adjudicator returned nothing"}
    try:
        s, e = raw.find("{"), raw.rfind("}") + 1
        out = json.loads(raw[s:e])
    except Exception:
        return {"status": "DISAGREE", "diff_summary": "unparseable adjudication"}
    if out.get("status") not in ("AGREE", "DISAGREE"):
        return {"status": "DISAGREE", "diff_summary": "unparseable adjudication"}
    return out


def merge(a: dict, b: dict, diff_summary: str) -> dict:
    """Keep the higher-detail wording, take the LOWER confidence of the two."""
    detailed = a if len(a.get("cause", "")) + len(a.get("effect", "")) >= \
        len(b.get("cause", "")) + len(b.get("effect", "")) else b
    node = dict(detailed)
    node.update({
        "confidence": min(float(a.get("confidence", 0.8)), float(b.get("confidence", 0.8))),
        "status": "AGREE",
        "extraction_pass": "A+B",
        "models": [a.get("model", ""), b.get("model", "")],
        "pass_a": {k: a.get(k) for k in ("cause", "effect", "quote", "confidence")},
        "pass_b": {k: b.get(k) for k in ("cause", "effect", "quote", "confidence")},
        "diff_summary": diff_summary,
        "verified": False,
        "verified_by": None,
        "reviewed": False,
        "review_outcome": None,   # set by a human: "passed" | "failed"
    })
    return node


def flagged(a: Optional[dict], b: Optional[dict], reason: str) -> dict:
    base = dict(a or b or {})
    base.update({
        "status": "DISAGREE",
        "extraction_pass": "A+B",
        "pass_a": {k: (a or {}).get(k) for k in ("cause", "effect", "quote", "confidence")},
        "pass_b": {k: (b or {}).get(k) for k in ("cause", "effect", "quote", "confidence")},
        "diff_summary": reason,
        "verified": False,
        "verified_by": None,
        "reviewed": False,
        "review_outcome": None,
    })
    return base


def write_metrics(fast: List[dict], priority: List[dict]) -> dict:
    """Per-topic-area stats. Real error rate and confidently-wrong depend on human
    review having happened, so they read review_outcome and stay null until it has."""
    areas: Dict[str, dict] = defaultdict(
        lambda: {"total": 0, "agree": 0, "reviewed": 0,
                 "failed_despite_agree": 0, "confidently_wrong": 0})
    for node in fast + priority:
        area = node.get("act", "unknown")
        s = areas[area]
        s["total"] += 1
        agree = node.get("status") == "AGREE"
        s["agree"] += int(agree)
        if node.get("review_outcome") in ("passed", "failed"):
            s["reviewed"] += 1
            if node["review_outcome"] == "failed" and agree:
                s["failed_despite_agree"] += 1
                if float(node.get("confidence", 0)) >= 0.8:
                    s["confidently_wrong"] += 1

    summary = {"timestamp": datetime.now(timezone.utc).isoformat(), "by_area": {}}
    for area, s in areas.items():
        summary["by_area"][area] = {
            **s,
            "agree_pct": round(s["agree"] / s["total"] * 100, 1) if s["total"] else 0.0,
            # None, not 0 — an unreviewed batch has an UNKNOWN error rate, and
            # printing 0% for it is the exact overclaim this pipeline exists to avoid.
            "real_error_pct": (round(s["failed_despite_agree"] / s["reviewed"] * 100, 1)
                               if s["reviewed"] else None),
        }
    with open(METRICS, "a") as fh:
        fh.write(json.dumps(summary) + "\n")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adjudicate", action="store_true",
                    help="use an LLM to judge matched pairs (needs OPENROUTER_API_KEY)")
    ap.add_argument("--model", default=ADJUDICATOR)
    ap.add_argument("--show", choices=["fast", "priority"], help="print a queue and exit")
    ap.add_argument("--metrics", action="store_true", help="recompute metrics and exit")
    args = ap.parse_args()

    if args.show:
        q = load(FAST if args.show == "fast" else PRIORITY)
        print(f"\n  {len(q)} nodes in {args.show} queue\n")
        for n in q:
            print(f"  [{n.get('status')}] {n.get('cause')} -> {n.get('effect')}")
            print(f"    {n.get('act','')} {n.get('section','')}")
            if n.get("status") == "DISAGREE":
                print(f"    A: {n['pass_a'].get('cause')} -> {n['pass_a'].get('effect')}")
                print(f"    B: {n['pass_b'].get('cause')} -> {n['pass_b'].get('effect')}")
            print(f"    {n.get('diff_summary','')}\n")
        return 0

    if args.metrics:
        s = write_metrics(load(FAST), load(PRIORITY))
        for area, st in s["by_area"].items():
            err = st["real_error_pct"]
            print(f"\n  {area}")
            print(f"    proposals {st['total']}   AGREE {st['agree_pct']}%")
            print(f"    reviewed  {st['reviewed']}/{st['total']}")
            print(f"    real error rate (failed despite AGREE): "
                  f"{'not yet reviewed' if err is None else str(err) + '%'}")
            print(f"    CONFIDENTLY WRONG: {st['confidently_wrong']}")
        return 0

    qa, qb = load(QUEUE_A), load(QUEUE_B)
    if not qa or not qb:
        print(f"\n  pass A: {len(qa)} proposals   pass B: {len(qb)} proposals")
        print("  Both passes must run before triage:")
        print("    python3 extract_edges.py --pass A --source ... --act ...")
        print("    python3 extract_edges.py --pass B --source ... --act ...\n")
        return 1

    pairs, only_a, only_b = pair_proposals(qa, qb)
    key = (os.environ.get("OPENROUTER_API_KEY", "") if uses_openrouter(args.model)
           else os.environ.get("OLLAMA_API_KEY", ""))
    if args.adjudicate and not key and uses_openrouter(args.model):
        print("ERROR: --adjudicate with an OpenRouter model needs OPENROUTER_API_KEY")
        return 1

    fast, priority = [], []
    for a, b in pairs:
        if args.adjudicate:
            verdict = adjudicate(a, b, key, args.model)
        else:
            # Without an adjudicator, only an exact cause+effect match counts as
            # agreement. Everything else is a human's problem, which is the safe
            # default when nothing has actually compared the two readings.
            same = (a.get("cause") == b.get("cause") and a.get("effect") == b.get("effect"))
            verdict = {"status": "AGREE" if same else "DISAGREE",
                       "diff_summary": "exact name match" if same
                       else "names differ; no adjudicator run"}
        if verdict["status"] == "AGREE" and float(a.get("confidence", 0)) >= 0.8:
            fast.append(merge(a, b, verdict.get("diff_summary", "")))
        elif verdict["status"] == "AGREE":
            priority.append(merge(a, b, verdict.get("diff_summary", "") + " (low confidence)"))
        else:
            priority.append(flagged(a, b, verdict.get("diff_summary", "")))

    for a in only_a:
        priority.append(flagged(a, None, "pass B proposed no matching rule for this provision"))
    for b in only_b:
        priority.append(flagged(None, b, "pass A proposed no matching rule for this provision"))

    json.dump(fast, open(FAST, "w"), indent=2)
    json.dump(priority, open(PRIORITY, "w"), indent=2)
    write_metrics(fast, priority)

    total = len(fast) + len(priority)
    print(f"\n  pass A {len(qa)}   pass B {len(qb)}   paired {len(pairs)}")
    print(f"  omission disagreements: {len(only_a)} A-only, {len(only_b)} B-only")
    print(f"\n  fast-review queue     {len(fast):4d}  ({len(fast)/total*100:.0f}%)"
          if total else "")
    print(f"  priority-review queue {len(priority):4d}  ({len(priority)/total*100:.0f}%)"
          if total else "")
    print("\n  AGREE is not verification. Nothing here is law until a person sets")
    print("  verified=true and review_outcome on each node.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
