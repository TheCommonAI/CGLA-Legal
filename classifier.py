"""Constrained LLM fact classifier for CGLA-Legal.

Replaces the free-text FACT_EXTRACTION_PROMPT + fuzzy-match rescue with a
constrained approach: the LLM selects from the actual graph node vocabulary.
No invented fact names, no fuzzy matching.

Flow:
  1. detect_domain(text)            → broad domain (keyword heuristic, no LLM)
  2. get_domain_vocab(domain, cg)   → sorted list of valid cause nodes for that domain
  3. classify(question, vocab, ...)  → LLM selects from list → validated facts
"""

import json
from typing import Callable, Dict, List, Optional

# ── Domain detection ───────────────────────────────────────────────────────────
# Ordered from specific to general so first match wins.
_DOMAIN_TRIGGERS: List[tuple] = [
    # Most specific first — prevents "legal aid" being swallowed by "criminal charges",
    # "jobseeker" by "will", etc.
    ("legal_aid",         ["legal aid", "legal assistance", "afford a lawyer", "lawyer cost",
                           "free legal", "eligible for legal aid", "get legal aid"]),
    ("social_security",   ["centrelink", "jobseeker", "job seeker", "newstart", "youth allowance",
                           "age pension", "mutual obligation", "services australia",
                           "jobseeker payments", "payments stop"]),
    ("family_violence",   ["intervention order", "ivo", "family violence", "domestic violence order",
                           "protection order", "apprehended violence", "personal violence order"]),
    ("commercial_lease",  ["commercial lease", "retail lease", "shop lease", "business premises lease",
                           "disclosure statement", "key money", "fit-out", "fitout",
                           "outgoings not specified", "assignment of lease"]),
    ("workers_comp",      ["workers comp", "workers compensation", "work injury", "workplace injury",
                           "injured at work", "hurt at work", "slipped at work", "fell at work",
                           "slipped on", "fractured my", "broke my wrist", "injured my back",
                           "return to work", "whole person impairment", "wpi", "work accident",
                           "at my workplace", "at the workplace", "while working"]),
    ("equal_opportunity", ["discrimination", "discriminated", "equal opportunity", "sexual harassment",
                           "sexual comments", "sexual remark", "sexual advance",
                           "protected attribute", "victimis", "indirect discrimination",
                           "direct discrimination", "harassed at work", "reasonable adjustment",
                           "standing desk", "accommodat", "disability discrimination"]),
    ("criminal",          ["assault", "shoplifting", "theft", "bail", "arrested", "charged with",
                           "self-defence", "self defence", "police custody", "criminal charge",
                           "stole", "stolen", "in custody", "remand",
                           "threatening to post", "threatened to post", "post my private photos",
                           "post private photos", "private photos online", "intimate images",
                           "invasive image", "nude photos", "blackmail", "extort"]),
    # NOTE: bare "estate" was removed as a trigger 2026-07 — it matched "real estate
    # agent" and mis-routed tenancy bond questions into the wills domain (a
    # substring trap of the same kind flagged in CLAUDE.md for "age"/"mortgage").
    # "inherit" (not just "inheritance") added to catch "I inherited ..." phrasing.
    ("wills",             ["will ", " will.", "deceased estate", "the estate of", "estate of the",
                           "administer the estate", "executor", "inherit", "intestacy",
                           "probate", "testamentary", "beneficiary", "died without a will",
                           "family provision", "left out of"]),
    ("consumer",          ["refund", "warranty", "consumer guarantee", "bought a ", "purchased a ",
                           "retailer", "exclusion clause", "faulty", "defect", "not working",
                           "stopped working", "broke down", "no refund", "engine fail",
                           "want my money back", "totally undriveable", "undriveable",
                           "money back", "only offer a repair", "want a refund"]),
    ("debt",              ["debt collector", "statute barred", "hardship notice", "bankruptcy",
                           "credit card", "mortgage payment", "loan repayment",
                           "cannot pay", "can't pay", "keep up with payment",
                           "collecting a debt", "chasing a debt", "owe money on"]),
    ("employment",        ["fired", "dismissed", "sacked", "redundant", "unfair dismissal",
                           "superannuation", "underpay", "general protections",
                           "adverse action", "parental leave", "induction module",
                           "my employer", "my boss", "workplace right",
                           "casual worker", "casual employee", "let me go", "let go",
                           "contractor", "work modules", "worked there for",
                           "workplace bullying", "bullying complaint", "bullied at work",
                           "demoted"]),
    # Before "tenancy" on purpose: a fence question routinely says "my landlord"
    # or "the rental next door", and tenancy would otherwise swallow it. "fence"
    # and "boundary" are specific enough to win when they appear.
    ("neighbour_disputes", ["fence", "fencing", "dividing fence", "boundary line",
                            "adjoining owner", "next door neighbour", "neighbour's tree",
                            "neighbours tree", "overhanging branch", "tree branches"]),
    ("tenancy",           ["landlord", "tenant", "rent", "rental", "bond", "evict",
                           "notice to vacate", "periodic tenancy", "fixed term lease",
                           "inspect my", "inspections"]),
]

# ── Domain → graph condition keys ─────────────────────────────────────────────
_DOMAIN_TO_CONDITIONS: Dict[str, List[str]] = {
    "tenancy": [
        "residential_tenancy_sa", "tenancy_termination", "periodic_tenancy_landlord_no_reason",
        "routine_inspection", "maintenance_dispute", "rent_increase", "bond_lodgement",
        "standard_rental_tenancy", "fixed_term_tenancy", "tenancy_family_violence",
        "tenancy_termination_tenant",
    ],
    "employment": [
        "unfair_dismissal", "unfair_dismissal_large_employer", "unfair_dismissal_small_employer",
        "wage_dispute", "employment_termination", "employment_rights_federal", "general_protections",
    ],
    "consumer": [
        "consumer_purchase", "consumer_protection",
    ],
    "debt": [
        "debt_hardship_federal", "credit_contract", "debt_collection", "insolvency",
    ],
    "family_violence": [
        "family_violence", "family_violence_sa",
    ],
    "workers_comp": [
        "workers_comp_sa",
    ],
    "equal_opportunity": [
        "equal_opportunity_sa",
    ],
    "wills": [
        "wills_sa", "wills_sa_2025",
    ],
    "legal_aid": [
        "legal_aid_application", "legal_aid_sa",
    ],
    "criminal": [
        "criminal_sa",
    ],
    "social_security": [
        "social_security",
    ],
    "commercial_lease": [
        "commercial_leases_sa",
    ],
    # One user-facing domain over two graph conditions: people do not know
    # whether their problem is "a fence problem" or "a tree problem" until they
    # have described it, and the retrieval shortlist should carry both.
    "neighbour_disputes": [
        "neighbour_disputes_sa", "dividing_fences_sa",
    ],
}

def domain_conditions(cg) -> Dict[str, List[str]]:
    """Domain → graph conditions, with anything unmapped auto-derived from the graph.

    _DOMAIN_TO_CONDITIONS above is a curated grouping (several conditions rolled
    into one user-facing domain). It is NOT the source of truth for what the
    system covers — the graph is. Any condition in the graph that no curated
    domain claims becomes its own domain automatically.

    This is load-bearing. Before this existed, adding an area to seed.py left it
    reachable ONLY via a hand-written keyword string in _keyword_facts(): six
    domains (road_traffic_sa, police_powers_sa, neighbour_disputes_sa, family_law,
    long_service_leave_sa, public_holiday) were invisible to the LLM path because
    nobody remembered to edit this dict. Adding law should mean editing seed.py
    and nothing else.
    """
    mapping = {d: list(cs) for d, cs in _DOMAIN_TO_CONDITIONS.items()}
    claimed = {c for cs in mapping.values() for c in cs}
    for _u, _v, data in cg.graph.edges(data=True):
        cond = data.get("condition")
        if cond and cond not in claimed:
            mapping.setdefault(cond, [cond])
    return mapping


def domain_jurisdiction(domain: str, cg) -> str:
    """Jurisdiction for a domain, preferring the curated map, else read off the graph."""
    if domain in _DOMAIN_JURISDICTION:
        return _DOMAIN_JURISDICTION[domain]
    conds = set(domain_conditions(cg).get(domain, []))
    for _u, _v, data in cg.graph.edges(data=True):
        if data.get("condition") in conds and data.get("jurisdiction"):
            return data["jurisdiction"]
    return "SA"


_DOMAIN_JURISDICTION: Dict[str, str] = {
    "tenancy":          "SA",
    "family_violence":  "SA",
    "workers_comp":     "SA",
    "equal_opportunity": "SA",
    "wills":            "SA",
    "legal_aid":        "SA",
    "criminal":         "SA",
    "commercial_lease": "SA",
    "neighbour_disputes": "SA",
    "employment":       "federal",
    "consumer":         "federal",
    "debt":             "federal",
    "social_security":  "federal",
}

_CLASSIFY_PROMPT = """\
You are a legal fact classifier for Australian law.

Read the situation and select ALL facts that apply from this EXACT list.
You MUST only return names from the list — no others, no variations.
Err on the side of including more facts — pick every fact that is present or clearly implied.

Available facts:
{fact_list}

Arithmetic context already extracted (use these to select correct threshold facts):
{arithmetic_facts}

Situation: {question}

Return JSON only:
{{"facts": ["exact_name_from_list", ...], "jurisdiction": "{jurisdiction}"}}

Only return empty facts [] if truly nothing in the list relates to the situation."""


def detect_domain(text: str) -> Optional[str]:
    """Return the broad legal domain for the question, or None if unclear."""
    tl = text.lower()
    for domain, triggers in _DOMAIN_TRIGGERS:
        if any(t in tl for t in triggers):
            return domain
    return None


def get_domain_vocab(domain: str, cg, as_of: Optional[str] = None) -> List[str]:
    """Return sorted list of valid input (cause) nodes for a domain from the live
    graph, as of the given date (default: today).

    Excludes nodes whose only edges have been temporally superseded — e.g. the
    pre-2021 "at least 60 days" notice threshold — since the classifier LLM has
    no other way to know a fact name is legally dead and would otherwise happily
    select it from a flat list of names.
    """
    if as_of is None:
        from datetime import date
        as_of = date.today().isoformat()
    conditions = set(domain_conditions(cg).get(domain, []))
    nodes: set = set()
    for u, _v, data in cg.graph.edges(data=True):
        if data.get("condition") not in conditions:
            continue
        if not cg._edge_valid_on(data, as_of):
            continue
        nodes.add(u)
    return sorted(nodes)


def classify_facts_constrained(
    question: str,
    cg,
    arithmetic_facts: Optional[Dict] = None,
    model: str = "meta-llama/llama-3.1-8b-instruct",
    call_llm_fn: Optional[Callable] = None,
) -> Optional[Dict]:
    """Constrained LLM classifier — returns same shape as _keyword_facts().

    Args:
        question:        User's plain-English question.
        cg:              LegalCausalGraph instance (used to get valid node names).
        arithmetic_facts: numeric_context dict from the arithmetic pre-pass (or {}).
        model:           LLM model string passed to call_llm_fn.
        call_llm_fn:     Callable(prompt, json_mode=True) → str | None.
                         Pass query._call_llm with model already bound, or a lambda.

    Returns:
        {"jurisdiction", "area", "facts", "numeric_context", "computed"} or None.
    """
    if call_llm_fn is None:
        return None

    # The keyword domain detector is a hint, not a gate. It used to return None
    # here and kill the whole LLM path, which meant a question had to match a
    # hand-written trigger string before the model was even allowed to look at
    # it — the opposite of why there is a model in the loop. On a miss we now
    # offer the full cause vocabulary and let the LLM decide; it is constrained
    # to exact node names either way, so a miss costs prompt size, not safety.
    domain = detect_domain(question)
    vocab = get_domain_vocab(domain, cg) if domain else sorted(cg.all_cause_nodes())
    if not vocab:
        return None

    jurisdiction = domain_jurisdiction(domain, cg) if domain else "SA"
    nc = arithmetic_facts or {}
    arith_str = json.dumps(nc) if nc else "none"

    prompt = _CLASSIFY_PROMPT.format(
        fact_list="\n".join(f"  - {n}" for n in vocab),
        arithmetic_facts=arith_str,
        question=question,
        jurisdiction=jurisdiction,
    )

    raw = call_llm_fn(prompt, json_mode=True)
    if not raw:
        return None

    start = raw.find("{")
    end = raw.rfind("}") + 1
    if start < 0 or end <= start:
        return None

    try:
        parsed = json.loads(raw[start:end])
    except json.JSONDecodeError:
        return None

    valid_nodes = set(vocab)
    raw_facts = parsed.get("facts") or []
    facts = [f for f in raw_facts if f in valid_nodes]

    if not facts:
        return None

    # Domain miss → we had no curated jurisdiction to use. Read it off the edges
    # the selected facts actually sit on rather than assuming SA: guessing SA on
    # a federal matter (consumer, employment, credit, social security) would also
    # arm the other-state fail-safe and turn a good answer into outside_scope.
    if domain is None:
        fact_set = set(facts)
        seen = {
            data["jurisdiction"]
            for u, _v, data in cg.graph.edges(data=True)
            if u in fact_set and data.get("jurisdiction")
        }
        if len(seen) == 1:
            jurisdiction = seen.pop()
        elif "federal" in seen:
            jurisdiction = "federal"

    return {
        "jurisdiction": jurisdiction,
        "area": domain,
        "facts": facts,
        "numeric_context": nc,
        "computed": {},
    }
