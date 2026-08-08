"""Knowledge-grounded textual entailment fact extractor.

This is the replacement for the 1100-line keyword pre-pass. Instead of matching
literal strings, it treats every graph cause-node as a *hypothesis* and asks:
does the user's situation (the premise) entail this fact?

Pipeline (premise = the user's question):
  1. numeric pre-pass    → deterministic. Numbers (rent, bond, notice days, tenure,
                           WPI %) never go to the LLM. Thresholds are pure arithmetic.
  2. candidate retrieval → narrow ~150 facts to a shortlist.
                           embeddings (semantic) when sentence-transformers is
                           available; graph domain-vocabulary otherwise.
  3. entailment select   → the LLM picks facts from the shortlist AND must quote the
                           exact span of the user's text that entails each one.
  4. verification        → we reject any fact whose evidence span is not actually
                           substantiated in the user's text (token overlap). A fact
                           the model cannot ground in the user's own words does not
                           enter the graph. This is the anti-hallucination guarantee.

Returns the same dict shape as _keyword_facts()/classify_facts_constrained() so it
drops into the existing pipeline:
    {"jurisdiction", "area", "facts", "numeric_context", "computed", "evidence"}
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Callable, Dict, List, Optional, Tuple

from fact_library import FactLibrary

# Residential Tenancies Regulations 2010 (SA) reg 8 — "For the purposes of
# section 61(3)(a) and (b) of the Act, the amount of $800 per week is
# prescribed." Rent at or below this caps the bond at four weeks rent; above it
# the cap is six weeks (RTA s.61(3)).
#
# The keyword pre-pass in query.py derives the same bond bands independently, so
# it imports this constant rather than repeating the figure. The two code paths
# duplicating the *threshold* is what let the graph model one bond limit where
# the Act has two; they must not also be able to disagree about the number.
PRESCRIBED_BOND_RENT_RATE = 800

# ── Optional embedding backend (dev accelerator; production degrades gracefully) ──
_EMBED_MODEL = None
_EMBED_AVAILABLE: Optional[bool] = None


def _embeddings_available() -> bool:
    global _EMBED_AVAILABLE, _EMBED_MODEL
    if _EMBED_AVAILABLE is not None:
        return _EMBED_AVAILABLE
    # Explicit override — lets us simulate the production slim image (no
    # sentence-transformers) even in a dev env that has it installed.
    if os.environ.get("ENTAILMENT_NO_EMBEDDINGS", "").lower() in ("1", "true", "yes", "on"):
        _EMBED_AVAILABLE = False
        return _EMBED_AVAILABLE
    try:
        from sentence_transformers import SentenceTransformer  # noqa: F401
        _EMBED_AVAILABLE = True
    except Exception:
        _EMBED_AVAILABLE = False
    return _EMBED_AVAILABLE


def _get_embed_model():
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        from sentence_transformers import SentenceTransformer
        _EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBED_MODEL


# ── Numeric pre-pass — keep arithmetic in code, never in the LLM ─────────────────
def _money(raw: str, suffix: str = "") -> int:
    """Parse a money figure that may be colloquial: '3000', '3,000', '3 grand',
    '3k', '500 bucks'. suffix carries a trailing 'grand'/'k' if matched separately."""
    n = int(raw.replace(",", ""))
    if "grand" in suffix or suffix.strip() == "k":
        n *= 1000
    return n


def extract_numeric_context(text: str) -> Dict[str, int]:
    """Pull the numbers that drive legal thresholds. Deterministic regex only.

    Handles colloquial money ('three grand', '3k', '500 bucks a week') because
    real people rarely type '$3000'. Arithmetic stays out of the LLM.
    """
    tl = text.lower()
    # normalise spelled-out small numbers that show up in money/notice contexts
    _words = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
              "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
    for w, d in _words.items():
        tl = re.sub(rf'\b{w}\b', d, tl)
    nc: Dict[str, int] = {}

    # weekly rent: "$500/week", "500 bucks a week", "500 a week"
    m = re.search(r'\$?(\d[\d,]*)\s*(?:bucks?\s*)?(?:/week|per week|weekly|a week|/wk|pw|\s*a\s*wk)', tl)
    if m:
        nc["weekly_rent"] = int(m.group(1).replace(",", ""))
    # bond: "$3000 bond", "bond of 3 grand", "3k bond", "three grand as a bond"
    m = (re.search(r'\$?(\d[\d,]*)\s*(grand|k)?\s*(?:as a\s*)?bond', tl)
         or re.search(r'bond\s*(?:of|is|:|for)?\s*\$?(\d[\d,]*)\s*(grand|k)?', tl))
    if m:
        nc["bond_asked"] = _money(m.group(1), m.group(2) or "")
    m = re.search(r'bond.{0,30}?(\d+)\s*weeks?', tl) or re.search(r'(\d+)\s*weeks?.{0,20}?bond', tl)
    if m:
        nc["bond_weeks_of_rent"] = int(m.group(1))
    # Notice-period days. Trigger on move-out/termination context too, not just the
    # literal word "notice" — "a written letter giving me 100 days to move out" is a
    # notice period even though it never says "notice".
    if any(w in tl for w in ("notice", "move out", "vacate", "to leave", "get out",
                              "terminate", "end the tenancy", "end my lease", "quit the")):
        m = re.search(r'(\d+)\s*days?\b', tl)
        if m:
            nc["days_notice_given"] = int(m.group(1))
    m = re.search(r'(\d+)\s*(?:months?|years?)\b', tl)
    if m:
        n = int(m.group(1))
        nc["tenure_months"] = n * 12 if "year" in m.group(0) else n
    m = re.search(r'(\d+)\s*%\s*(?:whole person impairment|wpi|impairment)', tl) or \
        re.search(r'(?:whole person impairment|wpi|impairment).{0,20}?(\d+)\s*%', tl)
    if m:
        nc["wpi_percent"] = int(m.group(1))
    # A 4-digit calendar year the debt/claim relates to ("back in 2015") — drives
    # statute-of-limitations / out-of-time facts deterministically.
    m = re.search(r'\b(19\d\d|20[0-4]\d)\b', tl)
    if m:
        nc["claim_year"] = int(m.group(1))
    return nc


def derive_numeric_facts(nc: Dict[str, int], domain: Optional[str]) -> List[str]:
    """Turn extracted numbers into the graph's threshold facts — pure arithmetic,
    no LLM. Only fires the facts whose numbers are unambiguous."""
    facts: List[str] = []
    # Bond band. RTA s.61(3) sets the limit at four weeks rent at or below the
    # prescribed $800/week and six weeks above it, so the band is measured here
    # and the applicable limit is decided in the graph. Only the 4-6 week band
    # depends on the rent tier; the other two are decided the same way at any
    # rent level.
    bond_weeks = None
    if "weekly_rent" in nc and "bond_asked" in nc:
        bond_weeks = nc["bond_asked"] / nc["weekly_rent"]
    elif "bond_weeks_of_rent" in nc:
        bond_weeks = nc["bond_weeks_of_rent"]
    if bond_weeks is not None:
        if bond_weeks <= 4:
            facts.append("bond_within_4_weeks_rent")
        elif bond_weeks > 6:
            facts.append("bond_exceeds_6_weeks_rent")
        else:
            facts.append("bond_between_4_and_6_weeks_rent")
            if nc.get("weekly_rent"):
                facts.append("weekly_rent_above_prescribed_bond_rate"
                             if nc["weekly_rent"] > PRESCRIBED_BOND_RENT_RATE
                             else "weekly_rent_at_or_below_prescribed_bond_rate")
            else:
                facts.append("weekly_rent_not_stated")
    if "days_notice_given" in nc and (domain in (None, "tenancy")):
        # Only a tenancy termination-notice threshold; the entailment step decides
        # whether the tenancy is actually periodic/no-reason before this matters.
        facts.append("notice_period_at_least_90_days" if nc["days_notice_given"] >= 90
                     else "notice_period_less_than_90_days")
    if "wpi_percent" in nc:
        p = nc["wpi_percent"]
        if p >= 35:
            facts.append("whole_person_impairment_at_least_35_percent")
        elif p >= 30:
            facts.append("whole_person_impairment_at_least_30_percent")
    # Employment tenure → minimum-period facts. Deterministic: the LLM should never
    # have to reason about whether 4 months is under the 6-month threshold.
    if "tenure_months" in nc and domain in ("employment",):
        t = nc["tenure_months"]
        if t < 6:
            facts.append("employed_less_than_6_months")
        elif t < 12:
            facts.append("employed_less_than_12_months")
    # Statute-of-limitations from a stated year — deterministic 6-year test.
    if "claim_year" in nc:
        from datetime import date
        years_ago = date.today().year - nc["claim_year"]
        if years_ago > 6:
            if domain == "employment":
                facts.append("underpayment_occurred_more_than_6_years_ago")
            elif domain == "debt":
                facts.append("debt_older_than_6_years")
    return facts


# Balance matters more than it looks. An earlier version led with "Return an
# EMPTY list ... Returning [] is correct and expected" and made 2 of its 4
# examples empty. Strong models read that as a caveat; a 9B read it as the
# instruction and returned [] for EVERY question — including "dad passed away
# and never made a will". That single prompt bias, not legal-reasoning ability,
# was most of the weak-model score gap.
#
# The []-bias is also redundant now: _mentions_uncovered_area() in query.py
# deterministically refuses the known-uncovered domains (IP, medical negligence,
# immigration, tax, defamation, traffic penalties) BEFORE this router is
# reached. Out-of-scope safety does not depend on the router being timid.
_DOMAIN_ROUTER_PROMPT = """\
Match this person's situation to the legal domains it belongs to.

Domains:
{domains}

Pick every domain that applies (at most 2). Use the exact names from the list.
Match on the SUBSTANCE of the situation, not the words used — people describe
legal problems in everyday language.

Examples:
- "My landlord kept my bond after I moved out" → {{"domains": ["tenancy"]}}
- "I was sacked after 5 months at a small cafe" → {{"domains": ["employment"]}}
- "dad passed away and never made a will, who gets his stuff" → {{"domains": ["wills"]}}
- "did my back in at work shifting boxes, do i get paid while im off" → {{"domains": ["workers_comp"]}}
- "cops pulled me over and want me to blow, do i have to" → {{"domains": ["road_traffic_sa"]}}
- "centrelink reckons they overpaid me" → {{"domains": ["social_security"]}}
- "some collector is chasing a debt from 2015" → {{"domains": ["debt"]}}
- "i want to fly a drone over my neighbours house" → {{"domains": []}}

Return [] only when nothing in the list covers the situation at all. If a
domain in the list plausibly fits, name it — a later stage checks the details
and will discard a wrong guess, so a near miss is cheap and silence is not.

Situation: {question}

Return JSON only: {{"domains": ["exact_domain_name", ...]}}"""


def _llm_route_domains(question: str, call_llm_fn: Callable, cg=None) -> List[str]:
    """Slim-image replacement for embedding retrieval: ask the LLM which legal
    domains the question belongs to. Domain classification is an easy task even
    for small models, and it sidesteps the keyword domain detector's blind spots
    on colloquial phrasing (the cause of the no-embeddings accuracy drop)."""
    from classifier import _DOMAIN_TO_CONDITIONS, domain_conditions
    # Derived from the live graph when available, so a new area in seed.py is
    # routable the moment it is seeded — no second list to remember to update.
    domains = sorted(domain_conditions(cg).keys() if cg is not None
                     else _DOMAIN_TO_CONDITIONS.keys())
    prompt = _DOMAIN_ROUTER_PROMPT.format(
        domains="\n".join(f"  - {d}" for d in domains),
        question=question.strip()[:600],
    )
    raw = call_llm_fn(prompt, json_mode=True)
    if not raw:
        return []
    start, end = raw.find("{"), raw.rfind("}") + 1
    if start < 0 or end <= start:
        return []
    try:
        picked = json.loads(raw[start:end]).get("domains", [])
    except (json.JSONDecodeError, ValueError, TypeError):
        return []
    valid = set(domains)
    return [d for d in picked if d in valid]


# ── Corpus embedding cache ───────────────────────────────────────────────────────
# The fact descriptions only change when seed.py or fact_library.py changes, but
# this used to be re-encoded on EVERY query: 402ms of waste per request against
# 27ms to encode the question itself. Computed once and invalidated by a
# fingerprint of the actual retrieval texts, so a re-seeded or edited graph
# rebuilds automatically and a stale cache cannot survive a change.
_CORPUS_CACHE: Optional[Tuple[str, List[str], object]] = None


def _corpus_fingerprint(texts: List[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _corpus_embeddings(cg, library: FactLibrary):
    """Return (causes, embedding_matrix) for the whole fact vocabulary, cached."""
    global _CORPUS_CACHE
    causes = sorted(cg.all_cause_nodes())
    texts = [library.retrieval_text(c) for c in causes]
    fp = _corpus_fingerprint(texts)
    if _CORPUS_CACHE is not None and _CORPUS_CACHE[0] == fp:
        return _CORPUS_CACHE[1], _CORPUS_CACHE[2]
    model = _get_embed_model()
    emb = model.encode(texts, normalize_embeddings=True)
    _CORPUS_CACHE = (fp, causes, emb)
    return causes, emb


def warm_corpus_cache(cg) -> bool:
    """Precompute the corpus embeddings. Call at app startup so the first real
    user query doesn't pay the one-off encode. No-op without embeddings."""
    if not _embeddings_available():
        return False
    _corpus_embeddings(cg, FactLibrary(cg))
    return True


# ── Candidate retrieval ──────────────────────────────────────────────────────────
def _retrieve_candidates(
    question: str,
    cg,
    library: FactLibrary,
    domain: Optional[str],
    top_k: int = 18,
    call_llm_fn: Optional[Callable] = None,
) -> List[str]:
    """Narrow the full fact vocabulary to a shortlist of candidate hypotheses.

    Two backends:
      • embeddings (dev / any image with sentence-transformers): semantic cosine,
        unioned with the keyword-detected domain vocab.
      • no embeddings (production slim image): an LLM domain-router picks the
        relevant domains, unioned with the keyword-detected domain vocab. This
        recovers most of the embedding accuracy without adding heavy deps.
    """
    all_causes = sorted(cg.all_cause_nodes())
    from classifier import get_domain_vocab

    # Keyword-detected domain vocab is always included when available — cheap and
    # guarantees retrieval never DROPS a fact the classifier would have offered.
    base: List[str] = get_domain_vocab(domain, cg) if domain else []

    if _embeddings_available():
        import numpy as np
        model = _get_embed_model()
        all_causes, c_emb = _corpus_embeddings(cg, library)
        q_emb = model.encode([question], normalize_embeddings=True)[0]
        sims = c_emb @ q_emb
        order = np.argsort(-sims)[: max(top_k, 1)]
        semantic = [all_causes[i] for i in order if sims[i] >= 0.18]
        out = list(base)
        for c in semantic:
            if c not in out:
                out.append(c)
        return out if out else semantic

    # No embeddings: LLM domain-router → union of routed domains' vocab.
    if call_llm_fn is not None:
        out = list(base)
        for d in _llm_route_domains(question, call_llm_fn, cg):
            for c in get_domain_vocab(d, cg):
                if c not in out:
                    out.append(c)
        # Trust the router as an out-of-scope gate: if neither the keyword detector
        # NOR the router found a relevant domain, the question is outside the graph's
        # scope (e.g. defamation). Return nothing rather than dumping all 150 facts,
        # which would invite a false positive on an out-of-scope question.
        return out
    # Router unavailable: keyword domain vocab, else the full set.
    return base if base else all_causes


# ── Jurisdiction inference from the graph itself ─────────────────────────────────
def _fact_jurisdictions(cg) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for u, _v, data in cg.graph.edges(data=True):
        if u not in out:
            j = data.get("jurisdiction")
            if j:
                out[u] = j
    return out


# ── Entailment prompt ────────────────────────────────────────────────────────────
_ENTAIL_PROMPT = """\
You are a legal fact-checker for Australian law. You are given a person's situation \
and a numbered list of candidate legal facts, each with a plain-English description.

Your job is ENTAILMENT: select a fact ONLY IF the person's situation clearly implies \
it is true. For every fact you select you MUST quote the exact words from the \
situation that prove it — copy them verbatim, do not paraphrase. If you cannot quote \
supporting words, do not select the fact.

Do NOT select facts that are merely plausible, related, or possible. Only what the \
situation actually says or unambiguously implies.

SITUATION:
{question}

CANDIDATE FACTS:
{candidates}

Numbers already extracted (trust these, do not re-derive): {numeric}

Return JSON only:
{{"selected": [{{"fact": "exact_fact_name", "evidence": "exact quote from the situation", "confidence": 0.0-1.0}}]}}

Return {{"selected": []}} if nothing in the list is entailed by the situation."""


def _content_tokens(s: str) -> set:
    stop = {"the", "a", "an", "my", "me", "i", "is", "was", "to", "of", "and", "in",
            "on", "for", "it", "they", "he", "she", "with", "at", "so", "but", "that",
            "this", "have", "has", "had", "been", "am", "are", "were", "his", "her"}
    toks = re.findall(r"[a-z0-9]+", s.lower())
    return {t for t in toks if t not in stop and len(t) > 1}


_ASK_PREFIXES = ("can i ", "can they ", "can he ", "can she ", "can my ", "is this ",
                 "is that ", "is it ", "what are my", "what can i", "what should i",
                 "do i have", "am i entitled", "am i able", "are they allowed",
                 "what happens", "what do i do", "how do i", "is there anything")


def _is_bare_ask(evidence: str) -> bool:
    """True if the evidence is the question's request ("Can I sue them?") rather
    than a fact describing the situation. Such a span appears in the question but
    grounds nothing — it's the trigger for out-of-scope false positives."""
    e = evidence.lower().strip().strip("?.! ")
    return any(e.startswith(p) for p in _ASK_PREFIXES)


def _evidence_supported(evidence: str, question: str, threshold: float = 0.6) -> bool:
    """Verify the model's quoted evidence is really in the user's text.

    Exact substring passes immediately. Otherwise require that most of the
    evidence's content tokens appear in the question — tolerant of minor rewording,
    intolerant of fabrication.
    """
    if not evidence:
        return False
    q = question.lower()
    if evidence.lower().strip() in q:
        return True
    ev_toks = _content_tokens(evidence)
    if not ev_toks:
        return False
    q_toks = _content_tokens(question)
    overlap = len(ev_toks & q_toks) / len(ev_toks)
    return overlap >= threshold


def extract_facts_entailment(
    question: str,
    cg,
    call_llm_fn: Callable,
    model: str = "meta-llama/llama-3.1-8b-instruct",
    min_confidence: float = 0.35,
    top_k: int = 18,
    debug: bool = False,
) -> Optional[Dict]:
    """Knowledge-grounded entailment extraction. Same return shape as the keyword
    pre-pass; None if nothing survives verification.
    """
    library = FactLibrary(cg)

    # 1. numeric pre-pass (deterministic)
    nc = extract_numeric_context(question)

    # rough domain hint (only used for the no-embeddings fallback + numeric gating)
    from classifier import detect_domain
    domain = detect_domain(question)

    numeric_facts = derive_numeric_facts(nc, domain)

    # 2. candidate retrieval
    candidates = _retrieve_candidates(question, cg, library, domain, top_k=top_k,
                                      call_llm_fn=call_llm_fn)
    if not candidates and not numeric_facts:
        return None

    # 3. entailment selection (LLM proposes, quoting evidence)
    # No numbering — a numbered list tempts weaker models to return the index
    # ("21") instead of the fact name. Bullet the exact names so the only thing
    # to copy is the name itself.
    cand_lines = []
    for c in candidates:
        desc = library.describe(c)
        cand_lines.append(f"  - {c}: {desc}")
    prompt = _ENTAIL_PROMPT.format(
        question=question.strip()[:800],
        candidates="\n".join(cand_lines) if cand_lines else "  (none)",
        numeric=json.dumps(nc) if nc else "none",
    )

    raw = call_llm_fn(prompt, json_mode=True) if candidates else None

    selected: List[Tuple[str, str, float]] = []
    if raw:
        start, end = raw.find("{"), raw.rfind("}") + 1
        if 0 <= start < end:
            try:
                parsed = json.loads(raw[start:end])
                for item in parsed.get("selected", []):
                    f = item.get("fact")
                    ev = item.get("evidence", "")
                    conf = float(item.get("confidence", 0.5) or 0.5)
                    selected.append((f, ev, conf))
            except (json.JSONDecodeError, ValueError, TypeError):
                pass

    # 4. verification — a fact enters the graph only if it is grounded in the user's
    #    OWN words, via one of three sources (all safe against hallucination):
    #      (a) the model quoted a span that is really in the user's text, OR
    #      (b) a clean curated phrase for the fact appears in the user's text
    #          (rescues correct facts the weak model failed to quote — e.g. it
    #           echoed the fact description instead of the situation), OR
    #      (c) the fact was derived deterministically from the numbers.
    def _phrase_grounded(fact: str) -> Optional[str]:
        ql = question.lower()
        for p in library.grounding_phrases(fact):
            if p and p.lower() in ql:
                return p
        return None

    valid_vocab = set(candidates)
    verified: List[str] = []
    rejected: List[Tuple[str, str, str]] = []
    for f, ev, conf in selected:
        if f not in valid_vocab:
            rejected.append((f, ev, "not-in-vocab"))
            continue
        if conf < min_confidence:
            rejected.append((f, ev, f"low-conf={conf}"))
            continue
        if _evidence_supported(ev, question) and not _is_bare_ask(ev):
            verified.append(f)
            continue
        # Model quote was missing, unverifiable, or just the question's ask-clause —
        # fall back to a curated phrase actually present in the user's text.
        rescue = _phrase_grounded(f)
        if rescue:
            verified.append(f)
            continue
        rejected.append((f, ev, "evidence-unverified-or-bare-ask"))

    # numeric facts are trusted (already deterministic) and prepended
    facts = list(dict.fromkeys(numeric_facts + verified))

    if debug:
        print(f"[entail] domain={domain} embeddings={_embeddings_available()}")
        print(f"[entail] numeric={nc} → {numeric_facts}")
        print(f"[entail] candidates({len(candidates)})={candidates}")
        print(f"[entail] verified={verified}")
        if rejected:
            print(f"[entail] REJECTED={rejected}")

    if not facts:
        return None

    # jurisdiction: infer from the graph edges of the selected facts (majority),
    # defaulting to SA. Federal facts (consumer/employment/debt/social security)
    # carry jurisdiction='federal' on their edges.
    jmap = _fact_jurisdictions(cg)
    jurs = [jmap.get(f) for f in facts if jmap.get(f)]
    # Federal only when a federal fact is actually present and federal facts are at
    # least as numerous as SA ones; otherwise default SA. Mixed sets are rare.
    jurisdiction = "federal" if jurs.count("federal") >= max(1, jurs.count("SA")) else "SA"

    return {
        "jurisdiction": jurisdiction,
        "area": domain or jurisdiction,
        "facts": facts,
        "numeric_context": nc,
        "computed": {},
        "evidence": {f: ev for f, ev, _ in selected if f in verified},
    }
