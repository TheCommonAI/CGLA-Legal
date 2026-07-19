#!/usr/bin/env python3
"""Propose causal-graph edges from primary legislation, with automatic verification.

THE PROBLEM THIS SOLVES
-----------------------
82% of edges in the graph carry provenance='prior_knowledge': the statute
citation was written from model recollection at seeding time. seed.py already
documents one batch that was wrong (family provision edges cited Wills Act 1936
s.20B; the correct authority is the Succession Act 2023). Generating more edges
that way scales the error with the volume.

THE MECHANISM
-------------
Make the citation an INPUT, not an OUTPUT. The model is handed the actual text
of a provision and must quote the span it relied on. We then check that quote
really appears in the source. A model cannot fabricate a reference to a document
it was just given, and a proposition it cannot ground in the text is dropped
automatically — no human in the loop for the rejection.

This is the same trick entailment.py::_evidence_supported() already uses at
query time to stop invented facts, applied at seed time to stop invented law.

    query time:  premise = user's question   -> quote must appear in it
    seed time:   premise = the legislation   -> quote must appear in it

WHAT IT DOES NOT DO
-------------------
Verification proves the model READ the provision, not that it UNDERSTOOD it. A
correctly-quoted but wrongly-reasoned edge still gets through. Output is a
REVIEW QUEUE, not something to merge into seed.py unread. It removes the
fabrication failure mode, which is the dangerous one, and makes human review
tractable by attaching the exact text to every proposal.

SOURCE TEXT
-----------
Fetching is deliberately not automated:
  - austlii.edu.au            403 to automated clients
  - legislation.sa.gov.au     403 to automated clients
  - legislation.gov.au        metadata API works; document text is behind an SPA
Download the authorised PDF/RTF once from legislation.sa.gov.au (SA) or
legislation.gov.au (federal) and drop it in sources/. That is better than
scraping for this purpose anyway: it is the authorised version, it carries a
compilation number you can cite, and the pipeline then runs offline and
reproducibly.

USAGE
    python3 extract_edges.py --list
    OPENROUTER_API_KEY=<k> python3 extract_edges.py \
        --source sources/residential_tenancies_act_1995.txt \
        --act "Residential Tenancies Act 1995 (SA)" \
        --jurisdiction SA --condition residential_tenancy_sa
    python3 extract_edges.py --review          # inspect the queue
"""
import argparse
import json
import os
import re
import sys
from typing import List, Optional

import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
SOURCES = os.path.join(ROOT, "sources")
QUEUE = os.path.join(ROOT, "edge_queue.json")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

EXTRACT_PROMPT = """\
You are converting Australian legislation into IF/THEN rules for a legal reasoning graph.

Below is the verbatim text of one provision. Propose every clear IF/THEN rule it
establishes — the conditions it sets and what legally follows from them.

ACT: {act}
SECTION: {section}

TEXT:
\"\"\"
{text}
\"\"\"

Rules for your output:
- "cause" and "effect" are snake_case fact names, lowercase, descriptive, no numbers
  as words. e.g. "notice_period_less_than_90_days" -> "notice_invalid"
- "quote" MUST be copied EXACTLY, character for character, from the TEXT above.
  It is checked automatically. If you cannot quote the text supporting a rule,
  do not propose that rule.
- "effect" should name a legal consequence, not restate the condition.
- Propose only what THIS text establishes. Do not add rules from your own
  knowledge of the area, however confident you are — they will be rejected.
- Return between 0 and 6 rules. Zero is a valid and useful answer for a
  definitional or machinery provision.

Return JSON only:
{{"rules": [{{"cause": "...", "effect": "...", "quote": "...", "confidence": 0.0-1.0}}]}}"""


def normalise(s: str) -> str:
    """Whitespace/quote-insensitive form for quote checking. Deliberately does
    NOT lowercase-strip punctuation beyond quote characters — we want a strict
    check, tolerant only of reflow and smart-quote substitution."""
    s = s.replace("’", "'").replace("‘", "'")
    s = s.replace("“", '"').replace("”", '"')
    s = s.replace("—", "-").replace("–", "-")
    return re.sub(r"\s+", " ", s).strip().lower()


def split_sections(text: str) -> List[dict]:
    """Split an Act into provisions. Matches common Australian drafting styles:
    '12—Heading' (SA em-dash style) and '12 Heading' (federal style)."""
    pattern = re.compile(r"^\s*(\d+[A-Z]{0,2})\s*[—–-]\s*(.{3,90})$|^\s*(\d+[A-Z]{0,2})\s+([A-Z].{3,90})$", re.M)
    marks = [(m.start(), m.group(1) or m.group(3), (m.group(2) or m.group(4)).strip())
             for m in pattern.finditer(text)]
    out = []
    for i, (pos, num, heading) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        body = text[pos:end].strip()
        if len(body) < 120:            # headings-only / table of contents entries
            continue
        out.append({"section": f"s.{num}", "heading": heading, "text": body[:6000]})
    return out


def call(prompt: str, model: str, key: str) -> Optional[str]:
    try:
        r = requests.post(
            OPENROUTER_URL,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                     "X-Title": "CGLA-Edge-Extraction"},
            json={"model": model, "messages": [{"role": "user", "content": prompt}],
                  "temperature": 0.0, "max_tokens": 1500},
            timeout=90,
        )
        if not r.ok:
            return None
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return None


def extract_from_section(sec: dict, act: str, model: str, key: str) -> dict:
    prompt = EXTRACT_PROMPT.format(act=act, section=f"{sec['section']} {sec['heading']}",
                                   text=sec["text"])
    raw = call(prompt, model, key)
    accepted, rejected = [], []
    if not raw:
        return {"accepted": [], "rejected": [], "error": "no response"}
    s, e = raw.find("{"), raw.rfind("}") + 1
    if not (0 <= s < e):
        return {"accepted": [], "rejected": [], "error": "no json"}
    try:
        rules = json.loads(raw[s:e]).get("rules", [])
    except json.JSONDecodeError:
        return {"accepted": [], "rejected": [], "error": "bad json"}

    haystack = normalise(sec["text"])
    for r in rules:
        quote = (r.get("quote") or "").strip()
        cause, effect = r.get("cause", ""), r.get("effect", "")
        if not (quote and cause and effect):
            rejected.append({**r, "reason": "missing field"})
            continue
        # THE CHECK. A quote that is not in the source means the model produced
        # the proposition from memory rather than from the provision in front of
        # it — exactly the failure mode that put a wrong Act into seed.py.
        if normalise(quote) not in haystack:
            rejected.append({**r, "reason": "quote not found in source"})
            continue
        accepted.append({**r, "section": sec["section"], "heading": sec["heading"]})
    return {"accepted": accepted, "rejected": rejected, "error": None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", help="path to a plain-text Act in sources/")
    ap.add_argument("--act", help='citation stem, e.g. "Residential Tenancies Act 1995 (SA)"')
    ap.add_argument("--jurisdiction", default="SA", choices=["SA", "federal"])
    ap.add_argument("--condition", help="graph condition key, e.g. residential_tenancy_sa")
    ap.add_argument("--model", default="anthropic/claude-sonnet-4.5")
    ap.add_argument("--limit", type=int, default=0, help="only process first N sections")
    ap.add_argument("--list", action="store_true", help="list sections found, no API calls")
    ap.add_argument("--review", action="store_true", help="print the queue, no API calls")
    args = ap.parse_args()

    if args.review:
        if not os.path.exists(QUEUE):
            print("  queue empty")
            return 0
        q = json.load(open(QUEUE))
        print(f"\n  {len(q)} proposed edges awaiting review\n")
        for e in q:
            print(f"  {e['cause']}")
            print(f"    -> {e['effect']}")
            print(f"    {e['act']} {e['section']} ({e['heading'][:50]})")
            print(f"    quote: \"{e['quote'][:110]}\"")
            print()
        return 0

    if not args.source:
        os.makedirs(SOURCES, exist_ok=True)
        have = [f for f in os.listdir(SOURCES) if not f.startswith(".")] if os.path.isdir(SOURCES) else []
        print(f"\n  sources/ contains: {have or '(empty)'}")
        print("\n  Add a plain-text Act, then re-run with --source. Fetching is manual by")
        print("  design — austlii and legislation.sa.gov.au both 403 automated clients, and")
        print("  the authorised PDF is the better artefact for citation anyway.\n")
        return 1

    text = open(args.source, encoding="utf-8", errors="replace").read()
    sections = split_sections(text)
    if args.limit:
        sections = sections[:args.limit]

    if args.list:
        print(f"\n  {len(sections)} sections parsed from {os.path.basename(args.source)}\n")
        for s in sections[:60]:
            print(f"  {s['section']:8s} {s['heading'][:66]}  ({len(s['text'])} chars)")
        return 0

    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        print("ERROR: set OPENROUTER_API_KEY")
        return 1

    queue = json.load(open(QUEUE)) if os.path.exists(QUEUE) else []
    n_acc = n_rej = 0
    print(f"\n  {len(sections)} sections from {args.act}")
    print("  '.' accepted  'x' rejected (unquotable)  '-' no rules\n  ", end="")

    for sec in sections:
        res = extract_from_section(sec, args.act, args.model, key)
        for a in res["accepted"]:
            queue.append({
                "cause": a["cause"], "effect": a["effect"],
                "condition": args.condition or "REVIEW_ME",
                "jurisdiction": args.jurisdiction,
                "confidence": min(float(a.get("confidence", 0.8) or 0.8), 0.95),
                "provenance": "statute_parsed",
                "statute": f"{args.act} {a['section']} — {a['heading']}",
                "quote": a["quote"], "section": a["section"], "heading": a["heading"],
                "act": args.act, "reviewed": False,
            })
        n_acc += len(res["accepted"])
        n_rej += len(res["rejected"])
        sys.stdout.write("." * len(res["accepted"]) + "x" * len(res["rejected"])
                         or ("-" if not res["error"] else "!"))
        sys.stdout.flush()

    json.dump(queue, open(QUEUE, "w"), indent=2)
    total = n_acc + n_rej
    print(f"\n\n  accepted {n_acc}   rejected {n_rej}"
          f"   ({n_rej / total * 100:.0f}% unquotable)" if total else "")
    print(f"  queue -> {os.path.basename(QUEUE)}  ({len(queue)} total)")
    print("\n  NOT verified law — verification proves the model read the provision,")
    print("  not that it reasoned correctly. Review before merging into seed.py.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# KNOWN LIMITATION — vocabulary drift.
# Generated fact names do not match the graph's existing conventions. A live run
# produced "landlord_requires_bond_exceeding_four_weeks_rent_and_rent_does_not_
# exceed_prescribed_rate" where the graph already has "bond_exceeds_4_weeks_rent",
# and emitted two near-duplicate edges for "require or receive" in one provision.
# Merging raw output would fragment the vocabulary and break BFS, since traversal
# depends on fact names matching what _keyword_facts()/entailment actually emit.
# Needed before this can feed seed.py at volume:
#   1. pass the existing cause-node vocabulary into the prompt and require reuse
#      where a fact already exists
#   2. dedupe proposals within a section
#   3. run graph_lint.py over the merged result
