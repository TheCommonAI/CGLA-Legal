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
import collections
import difflib
import json
import os
import re
import sys
from datetime import datetime
from typing import List, Optional

import requests

from llm_backend import FatalAPIError, call_llm, uses_openrouter

ROOT = os.path.dirname(os.path.abspath(__file__))
SOURCES = os.path.join(ROOT, "sources")
QUEUE = os.path.join(ROOT, "edge_queue.json")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Pass A and Pass B write to separate files so triage_edges.py can diff them.
# Pass B must not be able to see Pass A's output — that is the whole point of
# the second pass — so they never share a queue.
QUEUE_A = os.path.join(ROOT, "edge_queue_pass_a.json")
QUEUE_B = os.path.join(ROOT, "edge_queue_pass_b.json")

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

EXISTING GRAPH VOCABULARY:
The graph already uses the fact names below. Traversal only works when names match
exactly, so if a rule you are proposing involves a fact that is ALREADY in this list,
you MUST reuse that exact name rather than inventing a new one. Only coin a new name
when nothing here expresses the fact.
{vocabulary}

Rules for your output:
- "cause" and "effect" are snake_case fact names, lowercase, descriptive, no numbers
  as words. e.g. "notice_period_less_than_90_days" -> "notice_invalid"
- Prefer SHORT names. A name over ~6 words is almost always a condition and a
  qualifier fused together — split it, or reuse an existing name.
- Do not encode the whole provision in the name. "bond_exceeds_4_weeks_rent" is
  correct; "landlord_requires_bond_exceeding_four_weeks_rent_and_rent_does_not_
  exceed_prescribed_rate" is not.
- If one provision states a prohibition in alternative verbs ("require or receive"),
  that is ONE rule, not one per verb.
- "quote" MUST be copied EXACTLY, character for character, from the TEXT above.
  It is checked automatically. If you cannot quote the text supporting a rule,
  do not propose that rule.
- "effect" should name a legal consequence, not restate the condition.
- Propose only what THIS text establishes. Do not add rules from your own
  knowledge of the area, however confident you are — they will be rejected.
- Return between 0 and 6 rules. Zero is a valid and useful answer for a
  definitional or machinery provision.

Set "reused_vocabulary" to the list of names you took from the EXISTING GRAPH
VOCABULARY block, so drift can be measured.

Return JSON only:
{{"rules": [{{"cause": "...", "effect": "...", "quote": "...", "confidence": 0.0-1.0,
             "reused_vocabulary": ["..."]}}]}}"""


def normalise(s: str) -> str:
    """Whitespace/quote-insensitive form for quote checking. Deliberately does
    NOT lowercase-strip punctuation beyond quote characters — we want a strict
    check, tolerant only of reflow and smart-quote substitution."""
    s = s.replace("’", "'").replace("‘", "'")
    s = s.replace("“", '"').replace("”", '"')
    s = s.replace("—", "-").replace("–", "-")
    return re.sub(r"\s+", " ", s).strip().lower()


def load_vocabulary(jurisdiction: str) -> List[str]:
    """Existing fact names from the live graph, so the extractor reuses them.

    Without this the extractor coins a fresh name for a fact the graph already has,
    and the resulting edge cannot be merged: BFS matches fact names literally against
    what _keyword_facts() and entailment emit. A synonym is an orphan node."""
    try:
        from causal_graph import LegalCausalGraph
    except Exception:
        return []
    try:
        g = LegalCausalGraph()
        names = set(g.all_cause_nodes())
        for e in g.get_all_edges():
            if e.get("jurisdiction") in (jurisdiction, None):
                names.add(e.get("target") or e.get("effect") or "")
        return sorted(n for n in names if n)
    except Exception:
        return []


# What actually blocks a merge is a SYNONYM: a new name that means the same as one the
# graph already has, so BFS treats it as an unrelated node. A merely NOVEL name is not a
# problem — it is what growth looks like.
#
# An earlier version halted on novelty and keyed the threshold off how many edges cited
# the Act. The first live pilot (Return to Work, 20 sections, 2026-08-04) showed why
# that is wrong: it halted at 88% novelty, and on inspection ZERO of the 36 coined names
# were synonyms — nearest existing neighbour peaked at 0.68 similarity. The Act had 13
# edges, but they cite s.18/30/33/54/56/58/65, and the pilot was reading s.3-s.7. Edge
# count per Act says nothing about whether the PROVISIONS being read are modelled, so
# extracting a new part of a partly-modelled Act always false-positived.
SYNONYM_SIMILARITY = 0.75    # at/above this, a new name probably duplicates an old one
SYNONYM_HALT_RATE = 0.25     # halt if this share of coined names look like duplicates
DRIFT_MIN_SAMPLE = 20        # never judge on fewer accepted proposals than this


def existing_edges_for_act(act: str) -> int:
    """How much of this Act the graph already models. Reported for context only — it is
    deliberately NOT used to set the halt threshold (see the note above)."""
    try:
        from causal_graph import LegalCausalGraph
        return sum(1 for e in LegalCausalGraph().get_all_edges()
                   if (e.get("statute") or "").startswith(act))
    except Exception:
        return 0


# Tokens that flip a fact's meaning. Two names differing by one of these are OPPOSITES,
# never duplicates, however similar they look.
#
# This guard exists because pure similarity — string OR embedding — cannot see negation,
# and this vocabulary is built on complementary pairs. Measured on the real graph:
#
#   injury_arises_from_employment / injury_does_not_arise_from_employment   0.85 str, 0.84 emb
#   bond_exceeds_4_weeks_rent     / bond_within_4_weeks_rent                0.73 str, 0.89 emb
#
# Both pairs are contradictory facts. Embeddings scored the second HIGHER than several
# genuine duplicates, so switching to a semantic metric would have made this worse, not
# better. Merging a fact with its own negation is the most damaging error available here.
    # Derived from the 39 near-identical name pairs already in the live graph. Every
    # one of them is a DISTINCT fact, and in every case the distinction is carried by
    # a token from this set: a threshold number, a negation, a comparator, or an
    # outcome status. If the two names differ by any of these, they are different
    # facts no matter how similar the strings look.
    #
    #   whole_person_impairment_at_least_30_percent / ..._35_percent      0.98
    #   direct_discrimination_unlawful              / indirect_...        0.97
    #   notice_invalid                              / notice_valid        0.92
    #   discrimination_complaint_outside_12_months  / ..._within_...      0.89
_DISTINGUISHING = {
    # negation / polarity
    "not", "no", "non", "never", "without", "cannot", "fails", "failed", "nor",
    "excluding", "excluded", "unless", "except", "denied", "refused", "ineligible",
    # comparators and bounds
    "above", "below", "over", "under", "exceeds", "within", "outside", "inside",
    "before", "after", "least", "most", "more", "less", "than", "up", "down",
    # outcome status
    "valid", "invalid", "eligible", "satisfied", "owed", "entitled", "granted",
    "lawful", "unlawful", "compensable", "barred", "potentially", "ongoing",
    # kind-of qualifiers that split a rule into variants
    "direct", "indirect", "serious", "seriously", "partial", "total", "pro", "rata",
    # the legal subject. A rule about a child is not a rule about a spouse, even when
    # every other word matches (testator_failed_to_make_adequate_provision_for_* 0.90).
    "child", "children", "spouse", "partner", "parent", "dependant", "beneficiary",
    "employer", "employee", "worker", "contractor", "landlord", "tenant",
    "victim", "respondent", "applicant", "creditor", "debtor", "trustee", "executor",
}

_DIGIT_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
                "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
                "twelve": "12", "twenty": "20", "thirty": "30", "sixty": "60",
                "ninety": "90"}


def _tokens(name: str) -> set:
    """Token set with number-words normalised, so bond_exceeds_FOUR_weeks and
    bond_exceeds_4_weeks are recognised as the same fact rather than split by '4'."""
    return {_DIGIT_WORDS.get(t, t) for t in name.lower().split("_")}


def opposite_meaning(a: str, b: str) -> bool:
    """True if the names differ by a token that carries a legal distinction."""
    diff = _tokens(a) ^ _tokens(b)
    if diff & _DISTINGUISHING:
        return True
    # A differing threshold number is always a different rule (30% vs 35% impairment,
    # 60 vs 90 days notice, 6 vs 12 months service).
    return any(t.isdigit() for t in diff)


def _head(name: str) -> str:
    """The leading concept — 'claim' in claim_statute_barred. Two facts about different
    subjects are different facts even when the rest of the name matches, which is what
    made claim_statute_barred / debt_statute_barred score 0.77 as a false positive."""
    return name.lower().split("_", 1)[0]


def nearest_existing(name: str, vocabulary: List[str]) -> tuple:
    """Closest existing fact name and its similarity, for duplicate detection.

    Returns similarity 0.0 for candidates that are opposites or describe a different
    head concept, so they cannot be reported as duplicates."""
    if not vocabulary:
        return ("", 0.0)

    def score(k: str) -> float:
        if opposite_meaning(name, k) or _head(name) != _head(k):
            return 0.0
        return difflib.SequenceMatcher(None, name, k).ratio()

    best = max(vocabulary, key=score)
    return (best, score(best))


def count_synonyms(names: List[str], vocabulary: List[str]) -> int:
    return sum(1 for n in names if nearest_existing(n, vocabulary)[1] >= SYNONYM_SIMILARITY)


def format_vocabulary(names: List[str], cap: int = 400) -> str:
    if not names:
        return "  (graph is empty — coin new names)"
    return "\n".join(f"  {n}" for n in names[:cap])


def dedupe(rules: List[dict]) -> List[dict]:
    """Collapse near-duplicate proposals from one provision.

    A provision phrased "must not require or receive X" reliably produces two rules
    differing only in the verb. They share an effect and quote, so key on that."""
    seen, out = {}, []
    for r in rules:
        key = (r.get("effect", ""), normalise(r.get("quote", ""))[:120])
        if key in seen:
            # keep the shorter cause name — the longer one has the qualifier fused in
            if len(r.get("cause", "")) < len(seen[key].get("cause", "")):
                out[out.index(seen[key])] = r
                seen[key] = r
            continue
        seen[key] = r
        out.append(r)
    return out


# Page furniture in the authorised PDF-to-text. Left in place it caused two distinct
# faults, both measured: a quarter of "sections" were footers or contents entries, and
# provisions were fragmenting where a page break interrupted them (47 duplicate section
# numbers in the Residential Tenancies Act alone).
_FURNITURE = [re.compile(p, re.I) for p in [
    r"^\s*Version:\s",
    r"^\s*\d*\s*Published under the Legislation Revision and Publication Act \d{4}\s*\d*\s*$",
    r"^\s*Authorised Version\s+\w+\s+registered",
    r"^\s*Compilation No\.",
    r"^\s*Compilation date:",
    r"^\s*Registered:",
    r"^\s*\d{1,4}\s*$",                      # bare page numbers
    r"^\s*Contents\s*$",
    r"^\s*Endnotes\s*$",
    r"^\s*Legislative history\s*$",
]]

# Where the operative text begins, and where the amendment history takes over.
# End markers must be phrases that appear ONLY in the history block, not the running
# header above it: a bare "Endnotes" is printed on every federal page, so trimming at
# it would cut the Act in half. "About the endnotes" appears only in the real block.
_BODY_START = [r"enacts as follows", r"An Act relating to", r"An Act to "]
_BODY_END = [r"^\s*Legislative history\s*$", r"About the endnotes",
             r"^\s*Notes to the .* Act", r"^\s*Table of Amendments"]

# The same words appear as a contents entry in the first few percent of the document.
# Measured across the five sources in sources/: contents entries land at ~4%, the real
# history block at 72-88%. Anything past 40% is the real one.
_BODY_END_MIN_POSITION = 0.40

_SECTION_RE = re.compile(
    r"^\s*(\d+[A-Z]{0,4})\s*[—–-]\s*(.{3,90})$|^\s*(\d+[A-Z]{0,4})\s+([A-Z].{3,90})$", re.M)
# Federal Acts number Parts as "Part 2-1" and add a Chapter level above them.
_CONTAINER_RE = re.compile(
    r"^\s*((?:Schedule|Chapter|Part)\s+\d+(?:-\d+)?[A-Z]?(?:\s*[—–-]\s*.{0,60})?)\s*$", re.M)


_PAGE_NUM_EDGE = re.compile(r"^\s*\d{1,4}\s+(.*?)\s*$|^\s*(.*?)\s+\d{1,4}\s*$")
# A running title: the Act's own name, printed in the page footer beside the page
# number, e.g. "26 Fair Work Act 2009". Matching on "ends with Act <year>" keeps this
# away from genuine headings, which are rarely phrased that way.
_RUNNING_TITLE = re.compile(r"^.{0,80}\bAct\s+\d{4}(?:\s*[—–-]\s*[\d.]+)?$")


def _page_tail(s: str) -> str:
    m = _PAGE_NUM_EDGE.match(s)
    return ((m.group(1) or m.group(2) or "") if m else "").strip()


def strip_furniture(text: str) -> str:
    """Remove page headers/footers.

    This also repairs the fragmentation: a provision broken by a page break rejoins
    once the header/footer sitting between its halves is gone."""
    lines = text.split("\n")
    counts = collections.Counter(l.strip() for l in lines if l.strip())
    # Running titles that carry a page number are the harder case: "26 Fair Work Act
    # 2009" is unique as a whole line, so repetition alone will not catch it. Collect
    # the repeated *tails* and match against those instead.
    repeated = {s for s, n in counts.items() if n >= 8 and len(s) < 110 and not s.endswith(".")}
    tail_counts = collections.Counter(
        t for t in (_page_tail(l.strip()) for l in lines) if t)
    running_titles = {t for t, n in tail_counts.items()
                      if n >= 8 and _RUNNING_TITLE.match(t)}

    out = []
    for line in lines:
        s = line.strip()
        if not s:
            out.append(line)
            continue
        if any(f.match(s) for f in _FURNITURE):
            continue
        # Part/Schedule/Chapter headings are exempt from the repetition rule. They are
        # ALSO printed as running heads, so a Part long enough to span eight pages sees
        # its own real heading deleted — and then every Schedule clause collides with a
        # section of the same number, because nothing distinguishes them.
        if s in repeated and not _CONTAINER_RE.match(s):
            continue
        tail = _page_tail(s)
        if tail and (tail in repeated or tail in running_titles):
            continue
        out.append(line)
    return "\n".join(out)


def find_body(text: str) -> str:
    """Trim the table of contents off the front and the history off the back.

    MUST run before strip_furniture: the furniture filter deletes the very lines this
    uses as landmarks. Running it the other way round silently leaves the amendment
    tables in, and they parse as hundreds of phantom sections with headings like
    "April 2009"."""
    start = 0
    for pat in _BODY_START:
        m = re.search(pat, text, re.I)
        if m:
            start = m.end()
            break
    end = len(text)
    for pat in _BODY_END:
        hits = [m.start() for m in re.finditer(pat, text, re.M | re.I)]
        tail = [h for h in hits if h > len(text) * _BODY_END_MIN_POSITION]
        if tail:
            end = min(end, tail[0])
    return text[start:end]


_MONTHS = ("january february march april may june july august september october "
           "november december").split()
_DATE_HEADING = re.compile(r"^(" + "|".join(_MONTHS) + r")\s+\d{4}\b", re.I)


def _is_provision_heading(heading: str) -> bool:
    """Reject headings that are commencement-table rows rather than provisions.

    The s.2 commencement table is legitimately part of the Act, but its rows read as
    "26 May 2009" and match the section pattern exactly."""
    h = heading.strip()
    if _DATE_HEADING.match(h):
        return False
    if re.match(r"^(Act|Acts?)\s+No\.?\s*\d", h, re.I):
        return False
    return True


def split_sections(text: str, clean: bool = True, min_body: int = 200) -> List[dict]:
    """Split an Act into provisions. Matches common Australian drafting styles:
    '12—Heading' (SA em-dash style) and '12 Heading' (federal style).

    Section numbers legitimately repeat across Schedules, so each provision carries
    the Part/Schedule containing it — without that, an edge cited 's.5' is ambiguous
    between 'Application of Act' and a Schedule clause of the same number."""
    if clean:
        text = strip_furniture(find_body(text))

    containers = [(m.start(), m.group(1).strip()) for m in _CONTAINER_RE.finditer(text)]

    def container_at(pos: int) -> str:
        found = ""
        for cpos, label in containers:
            if cpos <= pos:
                found = label
            else:
                break
        return found

    marks = [(m.start(), m.group(1) or m.group(3), (m.group(2) or m.group(4)).strip())
             for m in _SECTION_RE.finditer(text)]
    out = []
    for i, (pos, num, heading) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        body = text[pos:end].strip()
        if len(body) < min_body:       # headings-only / residual contents entries
            continue
        if not _is_provision_heading(heading):
            continue
        container = container_at(pos)
        # Schedule clauses are cited as clauses, not sections.
        label = (f"{container} cl.{num}" if container.lower().startswith("schedule")
                 else f"s.{num}")
        out.append({"section": label, "heading": heading, "container": container,
                    "text": body[:6000]})
    return out


def call(prompt: str, model: str, key: str) -> Optional[str]:
    """Thin shim over llm_backend so --model alone selects the provider."""
    return call_llm(prompt, model, api_key=key, max_tokens=1500, temperature=0.0)


def extract_from_section(sec: dict, act: str, model: str, key: str,
                         vocabulary: str = "") -> dict:
    prompt = EXTRACT_PROMPT.format(act=act, section=f"{sec['section']} {sec['heading']}",
                                   text=sec["text"], vocabulary=vocabulary)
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
    for r in dedupe(rules):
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
        accepted.append({**r, "section": sec["section"], "heading": sec["heading"],
                         "container": sec.get("container", "")})
    return {"accepted": accepted, "rejected": rejected, "error": None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", help="path to a plain-text Act in sources/")
    ap.add_argument("--act", help='citation stem, e.g. "Residential Tenancies Act 1995 (SA)"')
    ap.add_argument("--jurisdiction", default="SA", choices=["SA", "federal"])
    ap.add_argument("--condition", help="graph condition key, e.g. residential_tenancy_sa")
    ap.add_argument("--model", default="")
    ap.add_argument("--pass", dest="pass_", choices=["A", "B"], default="A",
                    help="A = first extraction; B = independent cross-check (separate "
                         "queue, different default model, never sees A's output)")
    ap.add_argument("--limit", type=int, default=0, help="only process first N sections")
    ap.add_argument("--max-drift", type=float, default=None,
                    help="halt if this share of COINED names look like synonyms of "
                         "existing ones (0-1). Default 0.25; pass 0 to disable."
                         "models; pass 0 to disable the halt entirely.")
    ap.add_argument("--list", action="store_true", help="list sections found, no API calls")
    ap.add_argument("--review", action="store_true", help="print the queue, no API calls")
    args = ap.parse_args()

    # Different model families by default. Two runs of the same model on the same
    # statute agree with each other far more than either agrees with the law, so
    # sameness here would make the AGREE rate in triage meaningless.
    if not args.model:
        args.model = ("kimi-k2.6" if args.pass_ == "A" else "deepseek-v4-pro")
    queue_path = QUEUE_A if args.pass_ == "A" else QUEUE_B

    if args.review:
        if not os.path.exists(queue_path):
            print("  queue empty")
            return 0
        q = json.load(open(queue_path))
        print(f"\n  {len(q)} proposed edges awaiting review\n")
        for e in q:
            print(f"  {e['cause']}")
            print(f"    -> {e['effect']}")
            print(f"    {e['act']} {e['section']} ({e['heading'][:50]})")
            if e.get("container"):
                print(f"    in: {e['container'][:70]}")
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

    # Provider follows the model name: "/" means OpenRouter, otherwise Ollama.
    if uses_openrouter(args.model):
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if not key:
            print(f"ERROR: model {args.model!r} is an OpenRouter path — set OPENROUTER_API_KEY")
            return 1
    else:
        key = os.environ.get("OLLAMA_API_KEY", "")
        if not key:
            print(f"  no OLLAMA_API_KEY — trying local Ollama for {args.model!r}")

    queue = json.load(open(queue_path)) if os.path.exists(queue_path) else []
    if queue:
        # Snapshot before touching it. Proposals cost real credits, and a re-run that
        # loses them loses the money too — a 21-proposal pilot queue was destroyed
        # exactly this way on 2026-08-04. Automatic, because a rule that relies on
        # remembering to copy the file aside will eventually not be remembered.
        stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        backup = queue_path.replace(".json", f".{stamp}.bak.json")
        json.dump(queue, open(backup, "w"), indent=2)
        print(f"\n  {len(queue)} existing proposals backed up -> {os.path.basename(backup)}")
    vocab_names = load_vocabulary(args.jurisdiction)
    vocabulary = format_vocabulary(vocab_names)
    known = set(vocab_names)
    n_acc = n_rej = n_new_names = 0
    print(f"\n  pass {args.pass_}  model {args.model}")
    print(f"  {len(sections)} sections from {args.act}")
    print(f"  {len(vocab_names)} existing fact names supplied for reuse")

    halt_rate = SYNONYM_HALT_RATE if args.max_drift is None else args.max_drift
    coverage = existing_edges_for_act(args.act)
    print(f"  graph already holds {coverage} edges citing this Act (context only)")
    print(f"  halt if >{halt_rate:.0%} of coined names look like synonyms of existing ones")
    print("  '.' accepted  'x' rejected (unquotable)  '-' no rules\n  ", end="")

    halted = False
    coined: List[str] = []
    for sec in sections:
        try:
            res = extract_from_section(sec, args.act, args.model, key, vocabulary)
        except FatalAPIError as exc:
            # Stop at the first one. Continuing just repeats the same failure for
            # every remaining section and buries it in a wall of '!'.
            print(f"\n\n  ABORTED — {exc}")
            print(f"  {n_acc} proposals kept from the sections completed before this.")
            json.dump(queue, open(queue_path, "w"), indent=2)
            return 1
        for a in res["accepted"]:
            fresh = [n for n in (a["cause"], a["effect"]) if n not in known]
            n_new_names += len(fresh)
            coined.extend(fresh)
            queue.append({
                "cause": a["cause"], "effect": a["effect"],
                "condition": args.condition or "REVIEW_ME",
                "jurisdiction": args.jurisdiction,
                "confidence": min(float(a.get("confidence", 0.8) or 0.8), 0.95),
                "provenance": "statute_parsed",
                "extraction_pass": args.pass_,
                "model": args.model,
                "statute": f"{args.act} {a['section']} — {a['heading']}",
                "quote": a["quote"], "section": a["section"], "heading": a["heading"],
                # A section number can mean two things in one document: the Return to
                # Work Act reproduces the Service Standards, which restart at Part 1
                # with their own s.3. The reviewer needs to see which one this is.
                "container": a.get("container", ""),
                "act": args.act, "reviewed": False, "verified": False,
            })
        n_acc += len(res["accepted"])
        n_rej += len(res["rejected"])
        sys.stdout.write("." * len(res["accepted"]) + "x" * len(res["rejected"])
                         or ("-" if not res["error"] else "!"))
        sys.stdout.flush()

        # Check as we go, not at the end. Drift is a property of the prompt and the
        # vocabulary, so it shows up in the first twenty proposals and does not
        # improve later — spending the rest of the Act to confirm it is waste.
        if halt_rate and n_acc >= DRIFT_MIN_SAMPLE and coined:
            n_syn = count_synonyms(sorted(set(coined)), vocab_names)
            rate = n_syn / len(set(coined))
            if rate > halt_rate:
                halted = True
                print(f"\n\n  HALTED at {n_acc} proposals: {n_syn} of {len(set(coined))} "
                      f"coined names ({rate:.0%}) duplicate a name the graph already has.")
                print("  These edges will not merge — BFS matches fact names literally,")
                print("  so a synonym is an orphan node. Fix the vocabulary block or the")
                print("  prompt, then re-run. --max-drift 0 disables this check.")
                break

    json.dump(queue, open(queue_path, "w"), indent=2)
    total = n_acc + n_rej
    print(f"\n\n  accepted {n_acc}   rejected {n_rej}"
          f"   ({n_rej / total * 100:.0f}% unquotable)" if total else "")
    if n_acc:
        # Report novelty and synonymy separately — the pilot showed they diverge
        # completely (88% novel, 0% synonyms) and only the second blocks a merge.
        uniq = sorted(set(coined))
        n_syn = count_synonyms(uniq, vocab_names) if uniq else 0
        print(f"  novel fact names: {n_new_names} of {n_acc * 2} slots "
              f"({n_new_names / (n_acc * 2) * 100:.0f}%) — expected when reading "
              f"unmodelled provisions")
        print(f"  probable SYNONYMS: {n_syn} of {len(uniq)} coined names "
              f"({(n_syn / len(uniq) * 100) if uniq else 0:.0f}%) — this is the "
              f"merge blocker")
        if uniq and n_syn:
            print("\n  names to check before merging:")
            for n in uniq:
                near, r = nearest_existing(n, vocab_names)
                if r >= SYNONYM_SIMILARITY:
                    print(f"    {r:.2f}  {n}\n          ~ {near}")
    print(f"  queue -> {os.path.basename(queue_path)}  ({len(queue)} total)")
    print("\n  NOT verified law — verification proves the model read the provision,")
    print("  not that it reasoned correctly. Run the other pass, then triage_edges.py.\n")
    return 2 if halted else 0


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
