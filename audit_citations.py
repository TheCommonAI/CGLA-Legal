#!/usr/bin/env python3
"""Audit graph edge citations for correctness.

82% of edges carry provenance='prior_knowledge' — the statute reference was
written from model recollection at seeding time, not derived from legislation
text. seed.py already documents one batch that was wrong (family provision
edges cited Wills Act 1936 s.20B; the correct source is the Succession Act
2023). This measures how widespread that is.

TWO STAGES, and the distinction matters:

  stage 1 (this script) — a SCREEN, not verification. A strong model reviews
    each cause -> effect -> citation triple and flags ones it believes are
    wrong. Cheap, runs over everything, catches egregious errors. It is the
    same class of process that produced the errors, so a PASS here means
    "not obviously wrong", NOT "verified".

  stage 2 (manual/WebFetch) — verify the FLAGGED ones against primary sources
    (legislation.sa.gov.au, AustLII). Only this establishes correctness.

Usage:
    OPENROUTER_API_KEY=<key> python3 audit_citations.py
    OPENROUTER_API_KEY=<key> python3 audit_citations.py --sample 20
    OPENROUTER_API_KEY=<key> python3 audit_citations.py --model anthropic/claude-sonnet-4.5
    python3 audit_citations.py --report        # re-print last run, no API calls
"""
import argparse
import json
import os
import random
import sys
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from causal_graph import LegalCausalGraph          # noqa: E402
from seed import seed_legal_priors                 # noqa: E402

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "citation_audit.json")

REVIEW_PROMPT = """\
You are auditing a legal knowledge base for South Australian and Australian federal law.

One rule is stated below as a causal edge plus the statute it claims as authority.

  IF this fact is true:   {cause}
  THEN this follows:      {effect}
  Claimed authority:      {statute}
  Jurisdiction:           {jurisdiction}

Assess ONLY whether the claimed authority is correct for that proposition:
- Is the Act named the right Act for this subject matter?
- Is the section plausible for this proposition within that Act?
- Has this Act been repealed or replaced by a newer one for this topic?
- Does the legal proposition itself match what that provision actually does?

Reply as JSON only:
{{"verdict": "OK" | "WRONG" | "UNSURE", "issue": "<one sentence, empty if OK>", "suggested": "<corrected citation, empty if OK>"}}

Use WRONG only when you are confident the citation is incorrect or superseded.
Use UNSURE when you cannot recall the provision well enough to judge — that is a
useful and expected answer, and far better than guessing OK."""


def call(prompt, model, key):
    r = requests.post(
        OPENROUTER_URL,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                 "X-Title": "CGLA-Citation-Audit"},
        json={"model": model, "messages": [{"role": "user", "content": prompt}],
              "temperature": 0.0, "max_tokens": 300},
        timeout=60,
    )
    if not r.ok:
        return None
    return r.json()["choices"][0]["message"]["content"].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="anthropic/claude-sonnet-4.5")
    ap.add_argument("--sample", type=int, default=0, help="audit N random edges (0 = all)")
    ap.add_argument("--all-provenance", action="store_true",
                    help="include statute_parsed edges too (default: prior_knowledge only)")
    ap.add_argument("--report", action="store_true", help="re-print saved results, no API calls")
    args = ap.parse_args()

    if args.report:
        if not os.path.exists(OUT):
            print("no saved audit — run without --report first")
            return 1
        results = json.load(open(OUT))
        summarise(results)
        return 0

    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        print("ERROR: set OPENROUTER_API_KEY")
        return 1

    cg = LegalCausalGraph(db_path=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                               "legal_graph.db"))
    if cg.edge_count == 0:
        cg.seed(seed_legal_priors())

    edges = []
    for u, v, d in cg.graph.edges(data=True):
        if not args.all_provenance and d.get("provenance") != "prior_knowledge":
            continue
        edges.append({"cause": u, "effect": v, "statute": d.get("statute", ""),
                      "jurisdiction": d.get("jurisdiction", ""),
                      "provenance": d.get("provenance", "")})

    if args.sample and args.sample < len(edges):
        random.seed(42)          # reproducible sample
        edges = random.sample(edges, args.sample)

    print(f"\n  Auditing {len(edges)} edges with {args.model}")
    print("  STAGE 1 SCREEN ONLY — a PASS means 'not obviously wrong', not 'verified'\n")

    results = []
    for i, e in enumerate(edges, 1):
        prompt = REVIEW_PROMPT.format(**e)
        raw = call(prompt, args.model, key)
        verdict, issue, suggested = "ERROR", "no response", ""
        if raw:
            s, t = raw.find("{"), raw.rfind("}") + 1
            if 0 <= s < t:
                try:
                    p = json.loads(raw[s:t])
                    verdict = p.get("verdict", "ERROR")
                    issue = p.get("issue", "")
                    suggested = p.get("suggested", "")
                except json.JSONDecodeError:
                    pass
        results.append({**e, "verdict": verdict, "issue": issue, "suggested": suggested})
        mark = {"OK": ".", "WRONG": "X", "UNSURE": "?"}.get(verdict, "!")
        sys.stdout.write(mark)
        sys.stdout.flush()
        if i % 60 == 0:
            print(f"  {i}/{len(edges)}")
        time.sleep(0.1)

    print()
    json.dump(results, open(OUT, "w"), indent=2)
    summarise(results)
    return 0


def summarise(results):
    from collections import Counter
    c = Counter(r["verdict"] for r in results)
    n = len(results)
    print(f"\n{'=' * 74}")
    print(f"  {n} edges screened")
    for k in ("OK", "WRONG", "UNSURE", "ERROR"):
        if c.get(k):
            print(f"    {k:8s} {c[k]:4d}  ({c[k] / n * 100:.0f}%)")
    print("=" * 74)

    flagged = [r for r in results if r["verdict"] in ("WRONG", "UNSURE")]
    if flagged:
        print(f"\n  NEEDS PRIMARY-SOURCE VERIFICATION ({len(flagged)}):\n")
        for r in sorted(flagged, key=lambda x: x["verdict"]):
            print(f"  [{r['verdict']}] {r['cause'][:52]}")
            print(f"          -> {r['effect'][:60]}")
            print(f"          cites: {r['statute'][:88]}")
            if r["issue"]:
                print(f"          issue: {r['issue'][:88]}")
            if r["suggested"]:
                print(f"          maybe: {r['suggested'][:88]}")
            print()
    print(f"  saved -> {os.path.basename(OUT)}\n")


if __name__ == "__main__":
    sys.exit(main())
