#!/usr/bin/env python3
"""Verify edge citations against the authorised text of the Act.

Supersedes the recall-based screen in audit_citations.py for any Act we hold
locally. That screen asked a model whether a citation looked right FROM MEMORY,
which is the same process that produced the errors — and it showed exactly that
failure: it reported the Equal Opportunity Act 1984 (SA) as "repealed and
replaced by the Equal Opportunity Act 2010 (SA)". The 2010 Act is VICTORIAN.
The authorised SA consolidation in sources/ is stamped Version 1.4.2025, so the
Act is plainly in force, and 18 of that screen's 41 WRONG verdicts collapsed on
contact with the actual document.

This tool instead:
  1. resolves the Act named in the citation to a local source file
  2. pulls the cited section's REAL text out of it
  3. asks the model to judge the proposition against that text, in front of it

The model can still misread a provision, but it can no longer invent the
provision's existence, its subject matter, or the Act's repeal — which is where
the damage was.

Usage:
    python3 verify_citations.py --list-sources
    OPENROUTER_API_KEY=<k> python3 verify_citations.py
    OPENROUTER_API_KEY=<k> python3 verify_citations.py --act "Equal Opportunity"
    python3 verify_citations.py --report
"""
import argparse
import json
import os
import re
import sys
from typing import Optional, Tuple

import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
SOURCES = os.path.join(ROOT, "sources")
OUT = os.path.join(ROOT, "citation_verification.json")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Substring of the citation -> local source filename.
ACT_SOURCES = {
    "Residential Tenancies Act 1995": "residential_tenancies_act_1995_sa.txt",
    "Equal Opportunity Act 1984": "equal_opportunity_act_1984_sa.txt",
    "Legal Services Commission Act 1977": "legal_services_commission_act_1977_sa.txt",
    "Social Security (Administration) Act 1999": "social_security_administration_act_1999_cth.txt",
    "Fair Work Act 2009": "fair_work_act_2009_cth.txt",
}

VERIFY_PROMPT = """\
You are verifying one rule in a legal knowledge base against the actual text of
the provision it cites. The provision text below is authoritative — it is taken
verbatim from the authorised consolidation. Judge ONLY against it.

RULE
  IF:    {cause}
  THEN:  {effect}
  CITES: {statute}

ACTUAL TEXT OF THE CITED PROVISION
\"\"\"
{provision}
\"\"\"

Does this provision actually support that rule?

- "SUPPORTS"  — the provision establishes the proposition (wording may differ).
- "WRONG_SECTION" — the provision is about something else; the proposition may
  well be correct law but this is not its source.
- "PARTIAL"   — related, but narrower/broader than the rule claims (e.g. the
  section covers only one ground where the rule asserts all grounds).

Do not rely on your own knowledge of the Act. If the text above does not say it,
it does not support it.

Return JSON only:
{{"verdict": "SUPPORTS"|"WRONG_SECTION"|"PARTIAL", "why": "<one sentence>", "quote": "<exact supporting words from the text, empty if none>"}}"""


def find_source(statute: str) -> Optional[str]:
    for stem, fname in ACT_SOURCES.items():
        if stem.lower() in statute.lower():
            p = os.path.join(SOURCES, fname)
            if os.path.exists(p):
                return p
    return None


def parse_section(statute: str) -> Optional[str]:
    m = re.search(r"\bs\.?\s*(\d+[A-Z]{0,3})\b", statute)
    return m.group(1) if m else None


def _is_toc(heading: str, body: str) -> bool:
    """True if this match is a table-of-contents entry rather than a provision.

    Load-bearing. Without it the extractor fed TOC fragments to the verifier and
    15 of 62 verdicts came back WRONG_SECTION with the reviewer explicitly
    saying "this is a table of contents, not the section" — a tooling artefact
    reported as a legal finding. Federal Acts carry a ~40-page TOC whose entries
    match the same heading pattern as the real provisions.
    """
    if re.search(r"\.{4,}", heading):          # leader dots: "Payment ......... 231"
        return True
    head = body[:600]
    if len(re.findall(r"\.{4,}", head)) >= 2:  # several TOC lines in a row
        return True
    # A real provision has sentences; a TOC block is mostly short numbered lines.
    letters = sum(c.isalpha() for c in head)
    return letters < len(head) * 0.45


def _is_page_header(body: str) -> bool:
    """True if this match is a PAGE NUMBER followed by the running header, not a
    section. In the federal compilations every page carries a header, so page
    386 extracts as "386 Fair Work Act 2009 Compilation No. 72 ..." — which the
    section pattern matches whenever a page number collides with a section
    number being searched. This is what made s.386, s.382, s.394 and s.340 all
    report their "heading" as the Act's name in the first verification run.
    SA consolidations have the same shape with a different header line."""
    head = body[:160]
    return ("Compilation No." in head
            or "Compilation date" in head
            or "Published under the Legislation Revision" in head)


def extract_section(text: str, num: str, window: int = 2600) -> Tuple[Optional[str], Optional[str]]:
    """Return (heading, body) for a section, skipping table-of-contents decoys."""
    candidates = []
    for pat in (rf"^\s*{re.escape(num)}\s*[—–-]\s*(.{{3,90}})$",
                rf"^\s*{re.escape(num)}\s+([A-Z].{{3,90}})$"):
        for m in re.finditer(pat, text, re.M):
            heading = m.group(1).strip()
            body = text[m.start():m.start() + window]
            if _is_toc(heading, body) or _is_page_header(body):
                continue
            candidates.append((heading, body, len(body)))
    if not candidates:
        return None, None
    # Later occurrences are the substantive text; the TOC sits at the front.
    heading, body, _ = max(candidates, key=lambda c: c[2])
    return heading, body


def call(prompt: str, model: str, key: str) -> Optional[str]:
    try:
        r = requests.post(
            OPENROUTER_URL,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                     "X-Title": "CGLA-Citation-Verify"},
            json={"model": model, "messages": [{"role": "user", "content": prompt}],
                  "temperature": 0.0, "max_tokens": 500},
            timeout=90,
        )
        return r.json()["choices"][0]["message"]["content"].strip() if r.ok else None
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="anthropic/claude-sonnet-4.5")
    ap.add_argument("--act", help="only verify citations containing this substring")
    ap.add_argument("--list-sources", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    if args.list_sources:
        print()
        for stem, f in ACT_SOURCES.items():
            p = os.path.join(SOURCES, f)
            mark = f"{os.path.getsize(p):,} chars" if os.path.exists(p) else "MISSING"
            print(f"  {stem:46s} {mark}")
        print()
        return 0

    if args.report:
        if not os.path.exists(OUT):
            print("  no verification run yet")
            return 1
        summarise(json.load(open(OUT)))
        return 0

    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        print("ERROR: set OPENROUTER_API_KEY")
        return 1

    sys.path.insert(0, ROOT)
    from causal_graph import LegalCausalGraph
    from seed import seed_legal_priors
    cg = LegalCausalGraph(db_path=os.path.join(ROOT, "legal_graph.db"))
    if cg.edge_count == 0:
        cg.seed(seed_legal_priors())

    todo = []
    for u, v, d in cg.graph.edges(data=True):
        st = d.get("statute", "")
        if args.act and args.act.lower() not in st.lower():
            continue
        src, sec = find_source(st), parse_section(st)
        if src and sec:
            todo.append({"cause": u, "effect": v, "statute": st, "source": src,
                         "section": sec, "provenance": d.get("provenance")})

    print(f"\n  {len(todo)} edges cite an Act we hold locally — verifying against real text\n  ", end="")
    results = []
    cache = {}
    for e in todo:
        if e["source"] not in cache:
            cache[e["source"]] = open(e["source"], encoding="utf-8", errors="replace").read()
        heading, body = extract_section(cache[e["source"]], e["section"])
        if not body:
            results.append({**e, "verdict": "SECTION_NOT_FOUND", "why": "", "quote": "", "heading": ""})
            sys.stdout.write("?")
            sys.stdout.flush()
            continue
        raw = call(VERIFY_PROMPT.format(cause=e["cause"], effect=e["effect"],
                                        statute=e["statute"], provision=body[:5000]),
                   args.model, key)
        verdict, why, quote = "ERROR", "", ""
        if raw:
            s, t = raw.find("{"), raw.rfind("}") + 1
            if 0 <= s < t:
                try:
                    p = json.loads(raw[s:t])
                    verdict, why, quote = p.get("verdict", "ERROR"), p.get("why", ""), p.get("quote", "")
                except json.JSONDecodeError:
                    pass
        results.append({**e, "verdict": verdict, "why": why, "quote": quote, "heading": heading})
        sys.stdout.write({"SUPPORTS": ".", "PARTIAL": "~", "WRONG_SECTION": "X"}.get(verdict, "!"))
        sys.stdout.flush()

    print()
    for r in results:
        r.pop("source", None)
    json.dump(results, open(OUT, "w"), indent=2)
    summarise(results)
    return 0


def summarise(results):
    from collections import Counter
    c = Counter(r["verdict"] for r in results)
    n = len(results) or 1
    print(f"\n{'=' * 76}")
    print(f"  {len(results)} citations verified against authorised text")
    for k in ("SUPPORTS", "PARTIAL", "WRONG_SECTION", "SECTION_NOT_FOUND", "ERROR"):
        if c.get(k):
            print(f"    {k:18s} {c[k]:4d}  ({c[k] / n * 100:.0f}%)")
    print("=" * 76)
    bad = [r for r in results if r["verdict"] in ("WRONG_SECTION", "PARTIAL")]
    if bad:
        print(f"\n  NEEDS CORRECTION ({len(bad)}):\n")
        for r in sorted(bad, key=lambda x: x["verdict"]):
            print(f"  [{r['verdict']}] {r['cause'][:56]}")
            print(f"       -> {r['effect'][:60]}")
            print(f"       cites : {r['statute'][:80]}")
            print(f"       actual: s.{r['section']} is \"{(r.get('heading') or '?')[:62]}\"")
            if r["why"]:
                print(f"       why   : {r['why'][:100]}")
            print()
    print(f"  saved -> {os.path.basename(OUT)}\n")


if __name__ == "__main__":
    sys.exit(main())
