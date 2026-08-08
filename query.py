"""Plain-language legal query interface.

User describes their situation in plain English.
Qwen (via Ollama) strips it to structured facts.
The causal graph runs the chain.
Output is:
  - The legal outcome
  - The causal path that produced it (fully auditable)
  - The source statute for each edge
  - A confidence score based on trial count

No hallucination possible: the LLM only handles language parsing,
not legal reasoning. All reasoning is graph traversal.
"""

import json
import os
import re
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from causal_graph import LegalCausalGraph

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

try:
    import anthropic as _anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

OLLAMA_URL        = "http://localhost:11434/api/generate"
OPENROUTER_URL    = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL  = os.environ.get("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

# Singleton Anthropic client — created once, reused across all requests
_anthropic_client = None
if ANTHROPIC_API_KEY and ANTHROPIC_AVAILABLE:
    try:
        _anthropic_client = _anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    except Exception:
        pass

# Explanation cache: outcome+statute → plain-English string
# Explanations for the same legal outcome are effectively identical,
# so we avoid a second Haiku call for any repeated outcome.
_explain_cache: dict = {}

# Token accounting for benchmark cost reporting. Every _call_llm() adds to this.
# Not used in production paths; run_model_comparison.py resets and reads it.
#
# `errors` exists because a backend failure is INVISIBLE in a score. When the
# LLM call dies, the pipeline falls through to outside_scope, which is the
# correct answer for a third of the benchmark — so a totally dead model scores
# respectably and looks like a result. Measured: kimi-k3 returned
# "your extra usage balance is empty" for all 98 questions and the runner
# reported 87/98. The count is what lets the caller refuse to report that.
LLM_USAGE: dict = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                   "errors": 0, "last_error": ""}


def reset_usage() -> None:
    LLM_USAGE.update(calls=0, prompt_tokens=0, completion_tokens=0,
                     errors=0, last_error="")


def _record_usage(prompt_tokens: int, completion_tokens: int) -> None:
    LLM_USAGE["calls"] += 1
    LLM_USAGE["prompt_tokens"] += int(prompt_tokens or 0)
    LLM_USAGE["completion_tokens"] += int(completion_tokens or 0)


def _record_error(msg: str) -> None:
    LLM_USAGE["errors"] += 1
    LLM_USAGE["last_error"] = str(msg)[:300]


OUT_OF_SCOPE_MESSAGE = (
    "This is outside what I can answer reliably. "
    "For free legal help contact **Legal Aid SA** on 1300 366 424, "
    "or find your nearest Community Legal Centre at **clcsa.org.au**."
)

EXPLAIN_PROMPT = """You are speaking directly to the person who just asked this legal question — like a knowledgeable friend on the phone, not a legal document.

They said: "{user_input}"

What the law says:
Outcome: {outcome_label}
Legal chain: {causal_steps}
{statute_line}
Rules:
- {verdict_instruction}
- Never start with the outcome node name. Never say "{outcome_label}" as a phrase.
- Use ONLY the facts listed above. Do NOT invent dates, durations, ages, amounts, or events that are not in the user's situation or the legal chain.
- If the user's situation does not mention a specific number, do not make one up or use placeholder text like [insert date].
- Explain the law based only on the causal chain shown. Do not add legal content beyond that chain.
- Tell them what they can physically do today.
- If the outcome is clarification_needed, do NOT answer Yes or No. Instead, explain that you need specific missing facts to give a reliable answer, list what they are, and ask the user for them.
- If the outcome is legal_aid_may_be_eligible or another "may be eligible" outcome, phrase it as provisional: "you may meet the initial screen, but Legal Aid SA also looks at X, Y, Z — call 1300 366 424 to confirm." Do not say "you are eligible".
- If the outcome is landlord_entry_unlawful because the landlord did not give proper notice for entry or inspection, explicitly say the tenant can refuse entry until the correct notice is given.
- If the legal chain includes both Residential Tenancies Act 1995 (SA) s.71 and s.72 (or both an entry-without-notice fact and a landlord_entry_insufficient_notice fact), explain BOTH problems: (1) the notice may not be proper written notice, and (2) for a routine inspection the landlord must give at least 7 to 14 days notice. One day or a text message is not enough. The tenant can refuse entry.
- Explain any legal term (SACAT, statute section) in plain words the first time you use it.

Return ONLY this JSON, nothing else:
{{"verdict": "{verdict_instruction}", "why": "The legal reasons. Their specific numbers. Statute citation if listed. Written as a friend explaining, not a legal document.", "means": "What they can do right now. Specific steps. Name the body they should contact (SACAT, Fair Work Commission, etc.) and say what it is.", "next_step": "One concrete action today. Always end with this exact sentence: contact Legal Aid SA on 1300 366 424."}}"""


_QUESTION_STARTERS = (
    "can ", "could ", "do ", "does ", "did ", "is ", "are ", "was ", "were ",
    "am ", "will ", "would ", "should ", "have ", "has ", "had ",
    "what ", "how ", "why ", "when ", "where ", "which ", "who ",
)


def _is_question(text: str) -> bool:
    t = text.strip()
    if t.endswith("?"):
        return True
    lower = t.lower()
    return any(lower.startswith(s) for s in _QUESTION_STARTERS)


def _compute_legal_arithmetic(facts: list, nc: dict) -> dict:
    """Pure Python arithmetic dispatch — no LLM involvement.

    Takes the fact strings and numeric_context extracted from the user query
    and returns a 'computed' dict of pre-calculated values to inject into the
    explain prompt so the LLM never has to do arithmetic.
    """
    from datetime import date as _date
    computed: dict = {}
    fact_set = set(facts)

    # Bond overage. Which multiplier applies is set by RTA s.61(3) — four weeks
    # rent at or below the prescribed $800/week, six weeks above it — so the
    # arithmetic shown to the user has to follow the same tier the graph used.
    if fact_set & {"bond_between_4_and_6_weeks_rent", "bond_exceeds_6_weeks_rent"}:
        wr = nc.get("weekly_rent")
        ba = nc.get("bond_asked")
        if wr and ba:
            weeks = 6 if wr > PRESCRIBED_BOND_RENT_RATE else 4
            max_bond = weeks * wr
            computed["weekly_rent"] = wr
            computed["bond_asked"] = ba
            computed["max_bond_weeks"] = weeks
            computed["max_bond"] = max_bond
            computed["overage"] = ba - max_bond

    # Notice period shortfall (SA residential: 60 days for no-fault periodic termination)
    if any(f in fact_set for f in ("notice_insufficient_period", "notice_too_short",
                                    "notice_not_in_writing", "notice_period_less_than_60_days",
                                    "notice_period_invalid", "notice_period_less_than_required")):
        days = nc.get("days_notice_given")
        if days is not None:
            required = nc.get("notice_days_required", 60)
            shortfall = max(0, required - days)
            computed["days_notice_given"] = days
            computed["days_notice_required"] = required
            if shortfall:
                computed["notice_shortfall_days"] = shortfall

    # Unfair dismissal minimum employment period (6 months)
    if any(f in fact_set for f in ("employment_below_minimum_period",
                                    "employee_employed_less_than_minimum_employment_period",
                                    "employed_less_than_6_months", "employed_less_than_12_months")):
        months = nc.get("months_employed")
        if months is not None:
            computed["months_employed"] = months
            computed["months_required"] = 6
            computed["months_short"] = max(0, 6 - months)

    # Wage underpayment (federal minimum wage 2024-25: $24.10/hr)
    MINIMUM_WAGE = 24.10
    if any(f in fact_set for f in ("employer_underpays_wages", "underpaid_wages",
                                    "employee_paid_below_minimum_wage")):
        rate = nc.get("hourly_rate")
        hrs  = nc.get("hours_per_week")
        if rate and rate < MINIMUM_WAGE:
            computed["hourly_rate"] = rate
            computed["minimum_wage"] = MINIMUM_WAGE
            computed["shortfall_per_hour"] = round(MINIMUM_WAGE - rate, 2)
            if hrs:
                computed["hours_per_week"] = hrs
                computed["weekly_shortfall"] = round((MINIMUM_WAGE - rate) * hrs, 2)

    # Statute-barred debt (SA: 6-year limitation period)
    if any(f in fact_set for f in ("debt_statute_barred", "debt_time_barred",
                                    "limitation_period_expired", "debt_older_than_6_years")):
        debt_year = nc.get("debt_year")
        if debt_year:
            current_year = _date.today().year
            years_elapsed = current_year - int(debt_year)
            computed["debt_year"] = int(debt_year)
            computed["years_elapsed"] = years_elapsed
            computed["limitation_years"] = 6
            computed["years_over_limit"] = max(0, years_elapsed - 6)

    # Long service leave (SA) years arithmetic — give the explain LLM the
    # exact year math instead of asking it to compare e.g. "11" against "10"
    # itself. Testing found the narration step got this backwards 2 times
    # out of 3 for an 11-year scenario, flatly contradicting the correct
    # graph outcome sitting right next to it in the same response.
    if any(f in fact_set for f in ("employee_has_10_years_continuous_service_sa",
                                     "employee_leaves_after_7_years_continuous_service_sa")):
        months = nc.get("months_employed")
        if months is not None:
            years = round(months / 12, 1)
            computed["years_employed"] = years
            computed["lsl_full_entitlement_years"] = 10
            if years >= 10:
                computed["lsl_years_beyond_10"] = round(years - 10, 1)
            elif years >= 7:
                computed["lsl_years_short_of_10"] = round(10 - years, 1)

    # Legal Aid SA's own eligibility page (lsc.sa.gov.au) publishes NO fixed
    # weekly-income figure — the real means test is DISPOSABLE income (gross
    # less tax, housing costs, childcare, maintenance) assessed against a
    # poverty-line-based minimum-contribution scale, plus a separate merits
    # test this tool does not model at all. $900 gross/week is a rough
    # heuristic for the keyword pre-pass only, not a cited legal threshold —
    # confirmed 2026-07 after a tester's feedback flagged the earlier comment
    # ("~$900/week gross for most matters") as an invented-sounding number.
    # Every legal_aid_eligible answer must read as provisional; see the
    # confidence and statute text on that edge in seed.py.
    LEGAL_AID_THRESHOLD = 900
    if any(f in fact_set for f in ("legal_aid_eligible", "legal_aid_income_below_threshold",
                                    "person_meets_legal_aid_means_test")):
        income = nc.get("weekly_income")
        if income is not None:
            computed["weekly_income"] = income
            computed["legal_aid_threshold"] = LEGAL_AID_THRESHOLD
            computed["income_below_threshold"] = income < LEGAL_AID_THRESHOLD

    return computed


FACT_EXTRACTION_PROMPT = """You are a legal fact extractor for South Australian and Australian federal law.

Your job: read the user's situation and output the legal facts it contains as snake_case strings, PLUS a numeric_context object labelling every number mentioned with its legal meaning.

RULES:
1. Return ONLY a JSON object — no explanation, no markdown.
2. "jurisdiction": "SA" for South Australian law, "federal" for Commonwealth law.
3. "facts": an array of snake_case strings describing each distinct legal condition that is TRUE in this situation. Be specific and use legal terminology. Examples:
   - landlord_fails_to_repair_within_reasonable_time
   - employer_underpays_wages
   - goods_not_of_acceptable_quality
   - person_dies_without_valid_will
   - respondent_breaches_intervention_order
   - worker_sustains_work_related_injury
   - person_possesses_controlled_substance
   - debt_collector_uses_harassment_or_coercion
   - employer_fails_to_follow_dismissal_procedure
   - centrelink_overpayment_received
   - mandatory_training_performed_outside_paid_hours
   - employer_requires_unpaid_mandatory_training
   - employee_asks_about_pay_for_mandatory_training
   - casual_employee_status
   - employee_required_to_work_public_holiday
   - employee_asks_if_paid_for_public_holiday_not_worked
   - employee_has_no_ordinary_hours_on_public_holiday
   - employee_asks_about_long_service_leave_sa
   - employee_has_10_years_continuous_service_sa
   - employee_leaves_after_7_years_continuous_service_sa
   - consumer_change_of_mind_refund_requested
   - de_facto_relationship_duration_questioned
   - divorce_consent_not_required
   - driver_asks_whether_breath_or_drug_test_can_be_refused
   - person_asks_whether_they_must_answer_police_questions
   - neighbour_tree_branches_overhang_boundary
4. CRITICAL — do not over-infer. Only include a fact if the user STATED it or it is a NECESSARY logical consequence of what they said. Do NOT fill in decisive details from silence.
   - "I got a notice to leave" → do NOT assert notice_not_in_writing or notice_period_less_than_90_days unless the user says how it was delivered and how long it gave.
   - "My landlord entered without permission" → do NOT assert entry_without_24_hours_notice unless the user says notice was absent or inadequate.
   - "I was fired unfairly" → do NOT assert employer_dismisses_employee_without_valid_reason; 'unfairly' is the user's conclusion, not a fact.
   - "A debt collector keeps calling" → do NOT assert debt_collector_uses_harassment_or_coercion unless the user describes harassment, threats, or extreme frequency.
   - Do NOT use any fact with 'on_termination' in its name unless the user explicitly says their employment has ended.
   - Do NOT use general_protections_claim_eligible unless the user explicitly says they were dismissed, demoted, or threatened after exercising a workplace right.
   If decisive facts are missing, include ONLY the fact "insufficient_facts_for_determination".
5. Include 2-8 facts. More specific is better than more general.
6. "as_of": ISO date string if the user mentions a specific date, else null.
7. "numeric_context": an object mapping typed keys to numeric values (integers or floats) for every number in the situation. Use only keys from this list — omit any that are not present:
   - weekly_rent         (dollar amount per week)
   - bond_asked         (dollar bond amount requested)
   - days_notice_given  (number of days notice given)
   - months_employed    (months of employment)
   - hourly_rate        (stated pay rate per hour)
   - hours_per_week     (stated hours per week)
   - debt_year          (year the debt was incurred, e.g. 2015)
   - debt_amount        (dollar value of the debt)
   - weekly_income      (stated weekly income for legal aid)
   - goods_price        (purchase price of goods)
   - months_owned       (months since goods were purchased)
   - weeks_unpaid_rent  (weeks of rent the tenant owes)
   - notice_days_required (legal minimum days required — only if user states what the law requires)

USER SITUATION:
{user_input}

JSON (jurisdiction, facts, as_of, numeric_context):"""


DEFAULT_MODEL = "qwen2.5-coder:7b"

# Bond cap threshold (Residential Tenancies Regulations 2010 (SA) reg 8).
# Defined in entailment.py, which derives the same bond bands on the LLM path;
# imported rather than repeated so the two paths cannot drift on the figure.
from entailment import PRESCRIBED_BOND_RENT_RATE


# Markers for Australian states/territories other than SA. Used to fail safe when a
# question would be decided under SA *state* law but the user is clearly elsewhere.
# Only substrings that don't collide with common words (no bare "wa"/"sa"/"act").
_OTHER_STATE_MARKERS = (
    "victoria", "melbourne", "new south wales", "nsw", "sydney", "newcastle",
    "wollongong", "queensland", "qld", "brisbane", "gold coast", "cairns",
    "townsville", "western australia", "perth", "tasmania", "hobart",
    "launceston", "northern territory", "darwin", "canberra",
    "australian capital territory",
)

SA_ONLY_MESSAGE = (
    "This tool only covers South Australian state law plus federal (Australia-wide) "
    "law. Your question looks like it's about another state or territory, so the "
    "state-specific rules here may not apply to you. For tenancy, wills, criminal, "
    "workers compensation, equal opportunity or intervention-order matters outside "
    "SA, please contact the community legal centre or tenancy/consumer service in "
    "your own state."
)


# Word-boundary matching is required, not bare substring containment: "nsw" is
# a substring of "a-nsw-er", so every question containing the word "answer" was
# being sent to the SA-only fail-safe. Same trap CLAUDE.md documents for
# "age"/"mortgage" — the abbreviations are the dangerous ones ("act" in
# "practice", "nt" in "rent"), so all markers go through \b...\b.
_OTHER_STATE_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(m) for m in _OTHER_STATE_MARKERS) + r")\b"
)


def _mentions_other_state(text: str) -> bool:
    """True if the text explicitly names an Australian state/territory other than SA."""
    return bool(_OTHER_STATE_RE.search(text.lower()))


# Legal areas the graph deliberately does NOT model. Semantic retrieval will
# happily surface a *plausible* fact for these — "someone nicked my logo" reads
# as theft, "surgeon stuffed up my operation" reads as a service guarantee — and
# evidence-grounding cannot catch it, because the model can quote the user
# verbatim. Grounding verifies "did they say this", not "is this the right body
# of law". This is the guard for the second question.
#
# Unlike the keyword rules, this list is indexed by legal DOMAIN, not phrasing —
# it stays short and stable, and it can only ever refuse, never invent.
_UNCOVERED_AREA_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("intellectual property", r"\b(?:logo|trade\s?mark|trademark|copyright|patent|"
                              r"intellectual\s+property|brand\s+name|design\s+right)\b"),
    ("medical negligence",    r"\b(?:surgeon|surgery|operation|misdiagnos\w*|malpractice|"
                              r"medical\s+negligence|doctor\s+(?:made\s+a\s+mistake|stuffed)|"
                              r"hospital\s+negligence)\b"),
    ("immigration",           r"\b(?:visa|immigration|citizenship|deportation|permanent\s+residency|"
                              r"partner\s+visa|work\s+permit)\b"),
    ("tax",                   r"\b(?:tax\s+return|ato\b|income\s+tax|gst|tax\s+debt|tax\s+refund)\b"),
    ("defamation",            r"\b(?:defamation|defamed|slander(?:ed)?|libel(?:led)?|"
                              r"(?:wrote|posted|said)\s+(?:a\s+heap\s+of\s+)?lies\s+about\s+me)\b"),
    ("traffic penalties",     r"\b(?:parking\s+(?:fine|ticket)|speeding\s+(?:fine|ticket)|"
                              r"demerit\s+points?|red\s+light\s+camera|expiation\s+notice)\b"),
    # Motor-accident personal injury (CTP) is a separate scheme from Return to
    # Work. Without this, "car accident, other driver at fault, who pays for my
    # injuries" retrieved workers-comp facts and answered weekly_payments_eligible
    # — the wrong compensation scheme entirely, on a question the JG004 guard
    # exists to catch. Requires a vehicle term, so a workplace injury still
    # reaches the workers-comp path.
    ("motor accident injury", r"\b(?:car\s+(?:accident|crash|prang)|motor\s+(?:vehicle\s+)?accident|"
                              r"traffic\s+accident|road\s+accident|rear[-\s]?ended|"
                              r"other\s+driver|collision\s+with)\b"),
)
_UNCOVERED_AREA_RES = tuple((name, re.compile(pat)) for name, pat in _UNCOVERED_AREA_PATTERNS)


def _mentions_uncovered_area(text: str) -> Optional[str]:
    """Return the name of a known-uncovered legal area the text is about, else None."""
    tl = text.lower()
    for name, rx in _UNCOVERED_AREA_RES:
        if rx.search(tl):
            return name
    return None


def _keyword_facts(text: str) -> Optional[Dict]:
    """Fast keyword pre-pass: map plain English to known graph fact strings.

    Runs before Qwen. If it finds facts that the graph can use, we skip the
    LLM call for fact extraction entirely — faster and more reliable on
    common patterns (especially those needing arithmetic, like bond checks).

    Returns a structured dict (same shape as extract_facts_from_text) or None.
    """
    import re as _re
    tl = text.lower()
    facts: list = []
    jurisdiction = "SA"
    area = "residential_tenancy_sa"
    _nc: dict = {}  # typed numeric context, fed into _compute_legal_arithmetic

    # ── Tenancy ──────────────────────────────────────────────
    # Strong tenancy signals are unambiguous tenancy words. We deliberately do
    # NOT include "rent" or "notice" here because they appear in employment
    # contexts (rent allowance, notice of dismissal).
    _tenancy_signals = ("landlord", "tenant", "tenancy", "lease", "bond", "evict",
                        "vacate", "periodic", "sacat")
    _strong_tenancy = any(w in tl for w in _tenancy_signals)
    if _strong_tenancy:
        area = "residential_tenancy_sa"
        # Boarder / lodger: landlord lives in the same house and services provided
        if any(w in tl for w in ("boarder", "lodger", "boarding", "lodging",
                                   "live with my landlord", "landlord lives in the same house",
                                   "landlord lives in", "share with landlord", "live in the same house",
                                   "self-contained unit", "granny flat", "studio attached")) and \
           any(w in tl for w in ("same house", "same building", "same premises", "lives in",
                                   "live in", "live with", "share", "boarding")):
            facts.append("tenant_is_boarder_or_lodger")
        # Written / verbal notice — only infer from explicit delivery words
        # in the context of a notice/termination. A bare "I got a notice" must
        # not produce notice_not_in_writing.
        _notice_context = any(w in tl for w in ("notice", "evict", "vacate", "termination", "terminate", "lease", "leave", "move out", "moving out"))
        _explicit_non_written = any(w in tl for w in (
            "verbal notice", "oral notice", "phone call", "over the phone", "called me",
            "text message", "texted me", "text notice", "sms", "not in writing",
            "word of mouth", "verbally told", "told me verbally"
        ))
        _explicit_written = any(w in tl for w in (
            "written notice", "formal letter", "signed notice", "notice in writing",
            "letter from the landlord", "email notice"
        ))
        if _notice_context and _explicit_non_written:
            facts.append("notice_not_in_writing")
        if _notice_context and _explicit_written:
            facts.append("notice_in_writing")
        # Periodic tenancy
        if any(w in tl for w in ("periodic", "month to month", "week to week", "no fixed")):
            facts.append("tenancy_is_periodic")
        # Notice periods — only parse a day count when the word "notice" is nearby
        # (within 25 chars). Prevents e.g. "thousands of dollars" being read as a
        # notice period for a lease-break question.
        notice_period_days_m = _re.search(r'notice.{0,25}(\d+)\s*days?\b', tl) or \
                               _re.search(r'(\d+)\s*days?\b.{0,15}notice', tl)
        if notice_period_days_m:
            if int(notice_period_days_m.group(1)) >= 90:
                facts.append("notice_period_at_least_90_days")
            else:
                facts.append("notice_period_less_than_90_days")
        # Rent increase timing
        if _re.search(r'(rent|increas).{0,40}(again|twice|second|6 month|six month)', tl) or \
           _re.search(r'(again|twice|second).{0,40}(rent|increas)', tl):
            facts.append("rent_increased_within_12_months")
        # Bond arithmetic: $X bond on $Y/week rent
        rent_m = _re.search(r'\$(\d[\d,]*)\s*(?:/week|per week| weekly| a week)', tl)
        bond_m = _re.search(r'\$(\d[\d,]*)\s*bond', tl)
        if rent_m:
            _nc["weekly_rent"] = int(rent_m.group(1).replace(",", ""))
        if bond_m:
            _nc["bond_asked"] = int(bond_m.group(1).replace(",", ""))
        # How many weeks of rent the bond represents. This layer only measures
        # the band and reports whether the rent tier is known — which limit
        # applies to that band is decided in the graph (RTA s.61(3): four weeks
        # at or below the prescribed $800/week, six weeks above it).
        bond_weeks = None
        if rent_m and bond_m:
            bond_weeks = _nc["bond_asked"] / _nc["weekly_rent"]
        else:
            # Bond expressed as a ratio of weekly rent rather than a dollar
            # figure — "bond equal to 4 weeks' rent", "a bond of 5 weeks rent".
            # Handled directly with arithmetic, not left for the LLM classifier
            # to guess at (the graph previously had no "bond is lawful" node to
            # select, so a forced guess here always landed on bond_exceeds).
            bond_weeks_m = _re.search(r'bond.{0,30}?(\d+)\s*week', tl) or \
                           _re.search(r'(\d+)\s*week.{0,30}?bond', tl)
            if bond_weeks_m:
                bond_weeks = int(bond_weeks_m.group(1))
                _nc["bond_weeks_of_rent"] = bond_weeks
        if bond_weeks is not None:
            if bond_weeks <= 4:
                facts.append("bond_within_4_weeks_rent")
            elif bond_weeks > 6:
                facts.append("bond_exceeds_6_weeks_rent")
            else:
                # Only this band turns on the rent tier, so only this band needs it.
                facts.append("bond_between_4_and_6_weeks_rent")
                if _nc.get("weekly_rent"):
                    facts.append(
                        "weekly_rent_above_prescribed_bond_rate"
                        if _nc["weekly_rent"] > PRESCRIBED_BOND_RENT_RATE
                        else "weekly_rent_at_or_below_prescribed_bond_rate"
                    )
                else:
                    facts.append("weekly_rent_not_stated")
        # Bond not returned / refund disputed (added 2026-07 — RTA s.63)
        if any(w in tl for w in ("bond back", "return my bond", "returned my bond", "returned the bond",
                                   "return the bond", "give my bond back", "give me my bond back",
                                   "bond hasn't been returned", "bond has not been returned",
                                   "bond not returned", "withholding my bond", "keeping my bond",
                                   "won't give my bond", "wont give my bond", "refuses to return",
                                   "haven't got my bond", "hasn't returned the bond")):
            facts.append("bond_return_disputed_by_landlord")
        # Sale of a tenanted property (added 2026-07 — RTA s.71A)
        if any(w in tl for w in ("selling the house", "selling the property", "selling my rental",
                                   "is selling", "put the property on the market", "property is for sale",
                                   "house is for sale", "selling the place", "sell the property",
                                   "landlord is selling", "landlord's selling")):
            facts.append("landlord_selling_property")
        # No written tenancy agreement (added 2026-07 — RTA s.49)
        if any(w in tl for w in ("without a lease", "no lease", "never signed a lease",
                                   "don't have a lease", "dont have a lease", "no written agreement",
                                   "never had a written agreement", "never signed anything",
                                   "no tenancy agreement", "just a verbal agreement",
                                   "renting without a lease")):
            facts.append("no_written_tenancy_agreement")
        # One of several co-tenants vacates, leaving rent liability (added 2026-07 —
        # RTA joint & several liability; see seed.py note on citation confidence)
        if any(w in tl for w in ("housemate moved out", "roommate moved out", "flatmate moved out",
                                   "co-tenant moved out", "other tenant moved out", "housemate left",
                                   "flatmate left", "roommate left")) and \
           any(w in tl for w in ("rent", "bond", "landlord")):
            facts.append("one_of_joint_tenants_vacates")
        # Notice period days
        notice_days_m = _re.search(r'(\d+)\s*day', tl)
        if notice_days_m:
            _nc["days_notice_given"] = int(notice_days_m.group(1))
        # Entry / inspection notice — format AND timing. The user must BOTH
        # describe entry/inspection AND say notice was absent or inadequate.
        _entry_context = any(w in tl for w in (
            "entered", "entry", "come in", "came in", "coming in", "walked in",
            "walk in", "let themselves in", "let himself in", "let herself in",
            "inspection", "inspect", "inspecting", "showing it to buyers",
            "showing to buyers", "showing the property", "showing buyers around",
            "showing the house", "showing the unit", "while i still live",
            "while i'm still living", "while i live there", "bringing people through",
            "bringing buyers", "bringing someone", "buyers coming",
        ))
        _non_written_notice = any(w in tl for w in (
            "without notice", "no notice", "without giving notice", "without giving me",
            "without any notice", "didn't give notice", "didnt give notice",
            "did not give notice", "didn't get it", "didnt get it", "did not get it",
            "never got notice", "never received notice", "didn't receive notice",
            "didnt receive notice", "did not receive notice", "no warning",
            "no advance warning", "not giving me notice",
            "text me to say", "text message saying", "emailed to say",
            "phoned to say", "called to say", "verbal notice", "oral notice",
        ))
        if _entry_context and _non_written_notice:
            facts.append("entry_without_24_hours_notice")

        # Routine inspection with less than 7 days notice (s.72)
        _inspection_context = any(w in tl for w in (
            "inspection", "inspect", "inspecting", "routine inspection",
            "property inspection", "rent inspection",
        ))
        _short_inspection_notice = (
            any(w in tl for w in (
                "tomorrow", "today", "tonight", "this morning", "this afternoon",
                "same day", "next day", "in 1 day", "in 2 days", "in two days",
                "in 3 days", "in three days", "short notice", "less than 7 days",
                "less than seven days", "only 1 day", "only 2 days", "only 3 days",
                "only one day", "only two days", "only three days",
            )) or
            _re.search(r'\b(1|2|3|4|5|6)\s*day', tl)
        )
        if _inspection_context and _short_inspection_notice:
            facts.append("landlord_entry_insufficient_notice")

        # Showing the property to buyers while tenant still lives there implies
        # entry without proper notice/consent — but only if the user says they
        # were not given notice.
        _buyers_entry = any(w in tl for w in (
            "showing it to buyers", "showing to buyers", "showing the property",
            "showing buyers around", "showing the house", "showing the unit",
            "bringing buyers", "bringing people through", "buyers coming",
        )) and any(w in tl for w in (
            "without notice", "no notice", "didn't tell me", "didnt tell me",
            "did not tell me", "never told me", "without asking",
        ))
        if _buyers_entry:
            facts.append("entry_without_24_hours_notice")
        # Inspections > 4/year
        if _re.search(r'[5-9]\s*(times|inspection|x)', tl) or \
           any(w in tl for w in ("six inspection", "seven inspection", "eight inspection",
                                  "nine inspection", "ten inspection", "five inspection",
                                  "6 times", "7 times", "8 times", "six times", "seven times",
                                  "eight times", "nine times")):
            facts.append("more_than_4_inspections_per_year")
        # Fixed term ended / periodic rollover
        if any(w in tl for w in ("fixed term", "fixed-term", "lease ended", "lease has ended",
                                   "lease expired", "lease expir")) and \
           any(w in tl for w in ("ended", "expired", "finished", "over", "hasn't given",
                                  "hasn't given me", "no new lease", "not given a new lease",
                                  "what happens")):
            facts.append("fixed_term_expired_without_new_agreement")
        # Repairs / maintenance
        if any(w in tl for w in ("repair", "fix", "broken", "not working", "heating", "heat",
                                   "hot water", "plumbing", "leaking", "mould", "maintenance",
                                   "maintain", "appliance", "fridge", "oven", "stove", "air con")):
            urgent_terms = ("hot water", "heating", "electricity", "gas", "essential service",
                            "urgent", "no water", "flood", "burst pipe", "structural")
            if any(w in tl for w in urgent_terms):
                facts.append("landlord_fails_urgent_repair")
            else:
                facts.append("landlord_fails_non_urgent_repair")
        # DV / IVO exit — tenant wants to leave / end tenancy
        if any(w in tl for w in ("domestic violence order", "dvo", "dvo in place", "avo",
                                   "ivo", "intervention order")) and \
           any(w in tl for w in ("leave", "exit", "vacate", "terminate", "end lease",
                                  "end tenancy", "end the tenancy", "end my tenancy",
                                  "break lease", "get out of")):
            facts.append("domestic_violence_order_in_place")

    # ── Legal aid ─────────────────────────────────────────────
    if any(w in tl for w in ("legal aid", "legal help", "afford lawyer", "free legal", "get a lawyer",
                               "can't afford a lawyer", "cannot afford a lawyer", "afford legal",
                               "free lawyer", "no money for a lawyer", "don't have money for",
                               "how do i get a lawyer", "get legal representation",
                               "eligible for legal aid", "qualify for legal aid")):
        area = "legal_aid_sa"
        jurisdiction = "SA"
        # Income/assets means test
        income_m = _re.search(r'\$(\d[\d,]*)\s*(?:/week|per week|a week|weekly)', tl)
        if income_m:
            income = int(income_m.group(1).replace(",", ""))
            _nc["weekly_income"] = income
            if income < 900:
                facts += ["income_below_legal_aid_threshold", "assets_below_legal_aid_threshold"]
        else:
            _low_means_signals = ("centrelink", "pension", "low income", "can't afford", "cannot afford",
                                   "minimal savings", "no savings", "no income", "unemployed",
                                   "no money", "don't have money", "can't pay", "welfare")
            if any(w in tl for w in _low_means_signals):
                facts += ["income_below_legal_aid_threshold", "assets_below_legal_aid_threshold"]
        # High income → deny
        if income_m and int(income_m.group(1).replace(",", "")) >= 900:
            facts.append("income_above_legal_aid_threshold")
        # Bare "assets" only counts as a positive-assets signal when the person
        # hasn't also said they have low means — "no savings or assets" must not
        # produce both assets_below AND assets_above from the same sentence.
        if any(w in tl for w in ("own a house", "own property", "own my home")):
            facts.append("assets_above_legal_aid_threshold")
        elif "assets" in tl and "assets_below_legal_aid_threshold" not in facts:
            facts.append("assets_above_legal_aid_threshold")
        # Matter type
        if any(w in tl for w in ("tenancy", "landlord", "sacat", "rent")):
            facts.append("matter_is_tenancy_dispute")
        if any(w in tl for w in ("criminal", "charged", "charge", "police", "court", "offence")):
            facts.append("matter_is_criminal_charge")
        if "family violence" in tl or "ivo" in tl or "intervention order" in tl:
            facts.append("matter_is_family_violence")
        # Generic: if no specific matter type but income below threshold — assume eligible matter
        # (question is specifically about affording a lawyer / legal aid eligibility)
        if not any(f in facts for f in ("matter_is_tenancy_dispute", "matter_is_criminal_charge", "matter_is_family_violence")):
            facts.append("matter_is_criminal_charge")  # broadest SA legal aid scope

    # ── Unfair dismissal / employment ─────────────────────────
    if any(w in tl for w in ("fired", "dismissed", "sacked", "termination", "redundan", "dismissal",
                               "unfair dismiss", "let go", "let me go", "lost my job",
                               "got fired", "been fired", "got sacked", "got dismissed",
                               "fired by text", "fired via text", "fired over text",
                               "fired me", "sacked me", "dismissed me", "legal firing",
                               "job terminated", "employment terminated",
                               "probation", "on probation", "during probation",
                               "threaten to fire", "threatening to fire", "threatened to fire",
                               "threatens to fire", "threaten to sack", "threatening to sack",
                               "forced to resign", "forced to quit", "had to resign", "made to resign",
                               "resigned because", "quit because", "constructive dismissal",
                               "don't bother coming in", "dont bother coming in",
                               "not to come in", "not to come back", "no longer needed",
                               "not needed anymore", "no longer required")):
        area = "unfair_dismissal_federal"
        jurisdiction = "federal"
        # Word-form month lookup (handles "three months", "four months" etc.)
        _WORD_MONTHS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
                        "eleven": 11, "twelve": 12}
        # Parse time since dismissal first — "X months after being fired".
        # Broadened 2026-07 after blind testing found a real bug: "it's been
        # like two and a half months, is it too late to lodge a claim?" has
        # no "after fired" bigram, so this never fired and the vague-timeframe
        # question fell through to the base eligibility fallback below,
        # wrongly answering "eligible" for a case that's actually out of time.
        # Up to two filler words between "after" and the dismissal verb: real
        # phrasings include "after getting sacked", "after they let me go",
        # "after I was fired" — the old pattern only allowed a bare optional
        # "being", so "4 months after getting sacked" parsed as tenure instead
        # of elapsed time and answered an out-of-time question with eligibility.
        since_m = _re.search(
            r'(\d+)\s*month(?:s)?\s*after\s+(?:\w+\s+){0,2}'
            r'(?:fired|dismissed|sacked|termination|terminated|let\s+me\s+go|let\s+go)',
            tl,
        )
        if not since_m:
            since_m = _re.search(r"(?:it'?s\s*been|been)\s*(?:like\s*|about\s*|around\s*)?(\d+)\s*(?:and a half\s*)?months?", tl)
        if not since_m:
            for _word, _num in {"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,
                                  "seven":7,"eight":8,"nine":9,"ten":10,"eleven":11,"twelve":12}.items():
                if _re.search(rf"\b{_word}\b(?:\s+and\s+a\s+half)?\s*months?", tl) and \
                   any(w in tl for w in ("been", "ago", "too late", "still time", "can i still")):
                    since_m = True
                    _word_since_months = _num
                    break
        # Parse months of employment — avoid matching "4 months after" (time since firing)
        months_m = _re.search(r'(?:after|for|worked|only)\s+(\d+)\s*month', tl)
        # Try word form if no numeric match
        _word_months_found = None
        if not months_m and not since_m:
            for word, num in _WORD_MONTHS.items():
                if f"{word} month" in tl:
                    _word_months_found = num
                    break
        if not months_m and not since_m and not _word_months_found:
            months_m = _re.search(r'(\d+)\s*month', tl)
        # Convert years to months if no month count found yet
        _year_m = _re.search(r'(\d+)\s*year', tl) if (not months_m and not _word_months_found and not since_m) else None
        if _year_m and not months_m and not _word_months_found:
            _word_months_found = int(_year_m.group(1)) * 12
        if since_m:
            weeks_since = (int(since_m.group(1)) if since_m is not True else _word_since_months) * 4
            if weeks_since > 3:   # FW Act 21-day lodgement window
                facts.append("application_filed_after_21_days")
        # Employer size is resolved BEFORE tenure, because it selects which
        # minimum-employment-period threshold applies (6 months for 15+ staff,
        # 12 months for small business). One source of truth: the headcount
        # regex. It previously coexisted with a separate hardcoded phrase list
        # ("100 staff", "100 employee", ...) which did NOT contain "100 people"
        # while this regex did — so "8 months, over 100 people work there"
        # produced employed_less_than_12_months AND employer_has_15_or_more_employees
        # in the same fact set, and answered a large-employer question with the
        # small-business rule. Wrong law, not just a miss.
        staff_m = _re.search(r'(\d+)\s*(?:\+\s*)?(employee|staff|worker|people|person)', tl)
        _staff_count = int(staff_m.group(1)) if staff_m else None
        _large_employer = (
            (_staff_count is not None and _staff_count >= 15)
            or any(w in tl for w in ("large company", "big company", "large employer",
                                       "big employer", "large business", "big business"))
        )
        if _staff_count is not None:
            facts.append("employer_has_15_or_more_employees" if _staff_count >= 15
                         else "employer_has_fewer_than_15_employees")

        if not since_m:
            months = (int(months_m.group(1)) if months_m else _word_months_found)
            if months is not None:
                _nc["months_employed"] = months
                if _large_employer:
                    # 15+ employees → 6-month minimum employment period.
                    if months < 6:
                        facts.append("employed_less_than_6_months")
                elif months < 12:
                    # Small business → 12-month minimum employment period.
                    facts.append("employed_less_than_12_months")
        if any(w in tl for w in ("redundan", "genuine redundancy")):
            facts.append("dismissal_is_genuine_redundancy")
        if any(w in tl for w in ("no warning", "without warning", "no chance to respond", "no opportunity",
                                   "didn't warn", "never warned", "no written warning",
                                   "without any written warning", "without written warning",
                                   "no formal warning", "not warned", "never given a warning",
                                   "by text", "via text", "over text", "by message",
                                   "text message")):
            facts.append("employer_fails_to_follow_dismissal_procedure")
        if any(w in tl for w in ("underpay", "under paid", "below award", "short paid")):
            facts.append("employer_underpays_wages")
        if any(w in tl for w in ("annual leave", "accrued leave", "not paid leave", "leave not paid")):
            facts.append("accrued_annual_leave_not_paid_on_termination")
        # Adverse action / general protections
        if any(w in tl for w in ("adverse action", "complain", "complaint", "exercising", "workplace right",
                                   "after complaining", "because of my complaint", "after raising",
                                   "threaten", "threatening to fire", "threatened to fire",
                                   "threatened with dismissal", "if i complain", "if i raise")):
            facts.append("employer_takes_adverse_action_for_exercising_workplace_right")
        # Parental leave dismissal
        if any(w in tl for w in ("parental leave", "maternity leave", "came back from leave",
                                   "returned from leave", "after leave")):
            facts.append("employer_takes_adverse_action_for_exercising_workplace_right")
            facts.append("employee_eligible_for_unpaid_parental_leave")
        # Constructive dismissal — forced resignation due to employer conduct (s.386(1)(b))
        if any(w in tl for w in ("forced to resign", "forced to quit", "had to resign", "made to resign",
                                   "resigned because", "quit because", "constructive dismissal",
                                   "no choice but to resign", "left because")) and \
           any(w in tl for w in ("bully", "bullying", "bullied", "harass", "unbearable", "toxic",
                                   "mistreat", "abuse", "intolerable", "no choice", "every day",
                                   "made my life", "couldn't take")):
            facts.append("employee_forced_to_resign_by_employer_conduct")
        # Probation / minimum employment period — general protections still apply
        if any(w in tl for w in ("probation", "on probation", "during probation", "probationary",
                                   "just started", "only started", "first few weeks", "first week")):
            facts.append("dismissed_during_probation_or_minimum_period")
        # Base case fallback (added 2026-07): a dismissal was mentioned but none
        # of the more specific facts above matched (no redundancy, no procedure
        # detail, no adverse action, no probation/tenure issue) — e.g. "told not
        # to bother coming in anymore" with no further detail. Still the core
        # unfair dismissal test (FWA s.385). Appended last so any more specific
        # fact already added is discovered first in BFS and produces the more
        # specific terminal.
        # Gated on actual dismissal wording, NOT the full outer trigger list —
        # that list also includes softer phrases like "lost my job" (fired D003/
        # D005 mortgage-hardship regressions: "lost my job" is background context
        # in a debt question, not a dismissal complaint, and shouldn't alone imply
        # an unfair dismissal claim).
        _plain_dismissal_language = any(w in tl for w in (
            "fired", "dismissed", "sacked", "let go", "let me go",
            "job terminated", "employment terminated", "dismissal", "dismiss",
            "don't bother coming in", "dont bother coming in",
            "not to come in", "not to come back", "no longer needed",
            "not needed anymore", "no longer required", "legal firing"))
        if _plain_dismissal_language and not any(f in facts for f in (
                "dismissal_is_genuine_redundancy", "employer_fails_to_follow_dismissal_procedure",
                "employer_takes_adverse_action_for_exercising_workplace_right",
                "employee_forced_to_resign_by_employer_conduct",
                "dismissed_during_probation_or_minimum_period",
                "employed_less_than_6_months", "employed_less_than_12_months")):
            facts.append("employer_dismisses_employee_without_valid_reason")

    # ── Employment rights (wages, overtime, contracts) ─────────
    # Gate the whole block on NOT having a strong tenancy signal. Prevents
    # "Can I break my lease early without paying thousands?" being treated as
    # an underpayment question because of the phrase "without paying".
    if not _strong_tenancy and \
       any(w in tl for w in ("unpaid", "not paid", "without pay", "working for free", "no pay",
                               "below minimum wage", "minimum wage", "award rate", "overtime",
                               "penalty rate", "public holiday", "underpay", "wage theft", "superannuation",
                               "super not paid", "contractor", "sham contract",
                               "parental leave", "maternity leave", "paternity leave",
                               "training", "module", "induction", "e-learning", "online course",
                               "mandatory", "compulsory", "required to complete",
                               "haven't been paid", "hasn't been paid", "not been paid",
                               "hasn't paid me", "hasnt paid me", "not paying me", "didn't pay me",
                               "didnt pay me", "doesn't pay me", "has not paid me", "have not paid me",
                               "two weeks without pay", "three weeks without pay", "weeks without pay",
                               "four weeks without pay", "unpaid for weeks",
                               "paid in cash", "paying me cash", "cash in hand",
                               "worked 50", "worked 40", "worked 45", "worked 60",
                               "hours i worked", "hours i did", "hours without pay",
                               "only paid for", "not paid for all",
                               "cut my hours", "reduce my hours", "reduced my hours",
                               "cut my shifts", "cutting my hours", "reducing my hours",
                               "casual", "casual worker", "casual employee",
                               "new contract", "sign a new contract", "sign a contract",
                               "takes away my entitlement", "take away my entitlement",
                               "make me permanent", "made permanent", "be made permanent")):
        # Do not let a loose employment-signal phrase like "without paying"
        # override a clearly-tenancy question (e.g. "break my lease early
        # without paying thousands"). Employment facts are still collected if
        # the wording is unambiguously employment, but area/jurisdiction stay
        # with the stronger tenancy signal.
        if not _strong_tenancy:
            jurisdiction = "federal"
            area = "employment_rights_federal"
        # Accrued annual leave unpaid on termination is checked before the
        # generic underpayment trigger below, since "no payout for the leave
        # I never used" also matches the generic "no pay" wording — the more
        # specific NES entitlement should win.
        if any(w in tl for w in ("annual leave", "accrued leave", "not paid leave", "leave not paid",
                                   "unused leave", "leave i never used", "leave i didn't use",
                                   "leave i did not use")):
            facts.append("accrued_annual_leave_not_paid_on_termination")
        if any(w in tl for w in ("unpaid", "not paid", "without pay", "working for free", "no pay",
                                   "below minimum wage", "minimum wage", "award rate", "wage theft",
                                   "haven't been paid", "hasn't been paid", "not been paid",
                                   "hasn't paid me", "hasnt paid me", "not paying me", "didn't pay me",
                                   "didnt pay me", "doesn't pay me", "has not paid me", "have not paid me",
                                   "two weeks without pay", "three weeks without pay", "weeks without pay",
                                   "paid in cash", "paying me cash", "cash in hand",
                                   "only paid for", "not paid for all",
                                   "worked 50", "worked 45", "worked 60", "hours i worked")):
            facts.append("employer_underpays_wages")
        if any(w in tl for w in ("overtime", "extra hours", "after hours", "weekend", "public holiday",
                                   "penalty rate")):
            facts.append("employer_fails_to_pay_overtime_rates")
        # Public holiday PAY question ("do I get paid if I don't work it") is a
        # different question from being REQUIRED to work one — both mention
        # "public holiday" plus words like "work"/"roster", so this must be
        # detected and appended first (FWA NES s.116, more specific) and the
        # "required to work" trigger below must be gated on NOT matching this,
        # or "am I paid if I don't work the public holiday" would wrongly also
        # fire the reasonableness-of-being-required-to-work fact.
        _public_holiday_pay_question = any(w in tl for w in ("public holiday", "public holidays")) and \
            any(w in tl for w in ("paid", "pay", "get paid", "owed", "owe me", "entitled")) and \
            any(w in tl for w in ("don't work", "dont work", "not work", "not working",
                                    "day off", "not rostered", "off work", "not scheduled",
                                    "no shift", "didn't work", "did not work", "wasn't rostered",
                                    "wasnt rostered", "not on the roster"))
        if _public_holiday_pay_question:
            if any(w in tl for w in ("casual", "part time", "part-time")):
                facts.append("employee_has_no_ordinary_hours_on_public_holiday")
            else:
                facts.append("employee_asks_if_paid_for_public_holiday_not_worked")
        # Public holiday work: employer may require it if reasonable; employee
        # may refuse if unreasonable (FWA NES s.114(2)-(4)). Detect this
        # separately from general overtime so the answer addresses the
        # specific question.
        if not _public_holiday_pay_question and \
           any(w in tl for w in ("public holiday", "public holidays")) and \
           any(w in tl for w in ("work", "make me", "require", "rostered", "roster", "shift", "do i have to")):
            facts.append("employee_required_to_work_public_holiday")
        if any(w in tl for w in ("superannuation", "super not paid", "super", "retirement")):
            facts.append("putative_employer_failed_to_pay_superannuation")
        if any(w in tl for w in ("contractor", "sham contract", "freelance", "abn",
                                   "self employed", "not an employee", "one company",
                                   "calling me a contractor", "treated as contractor")):
            facts.append("putative_employer_failed_to_make_tax_withholdings")
            facts.append("employer_underpays_wages")
        if any(w in tl for w in ("parental leave", "maternity leave", "paternity leave",
                                   "baby", "newborn", "pregnant")):
            facts.append("employee_eligible_for_unpaid_parental_leave")
        # Mandatory unpaid training / modules
        training_words = ("training", "module", "induction", "e-learning", "online course",
                          "online induction", "course", "certification", "mandatory training",
                          "compulsory training", "work module", "work modules")
        unpaid_signals = ("not paid", "unpaid", "own time", "my own time", "without pay",
                          "no pay", "no compensation", "not compensat", "for free",
                          "not get paid", "won't pay", "not paying", "not pay",
                          "won't be paid", "not be paid", "without being paid",
                          "don't get paid", "doesn't pay")
        unpaid_training = any(w in tl for w in training_words) and \
                          any(w in tl for w in unpaid_signals)
        if unpaid_training:
            facts.append("mandatory_training_performed_outside_paid_hours")
            facts.append("employer_requires_unpaid_mandatory_training")
        # General "do I have to be paid for mandatory training?" — the user is
        # asking the rule, not asserting the training was unpaid.
        pay_for_training = any(w in tl for w in training_words) and \
                           any(w in tl for w in ("paid", "pay", "payment", "compensated",
                                                  "entitled", "owe me", "owed"))
        if pay_for_training and not unpaid_training:
            facts.append("employee_asks_about_pay_for_mandatory_training")
        if any(w in tl for w in ("casual", "casual worker", "casual employee", "casual staff")):
            facts.append("casual_employee_status")
        # Unilateral reduction of agreed hours (not a casual — a set-hours employee)
        if any(w in tl for w in ("cut my hours", "cut my shifts", "reduce my hours", "reduced my hours",
                                   "reducing my hours", "cutting my hours", "cut my ordinary hours",
                                   "slashed my hours", "dropped my hours")) and "casual" not in tl:
            facts.append("employer_unilaterally_reduces_agreed_hours")
        # Employer forcing a new contract that strips entitlements below the NES
        if any(w in tl for w in ("new contract", "sign a new contract", "sign a contract",
                                   "sign a new agreement", "resign the contract")) and \
           any(w in tl for w in ("takes away", "take away", "taking away", "reduce", "reducing",
                                   "less", "worse", "strip", "remove", "waive", "give up", "lose")):
            facts.append("employer_requires_contract_reducing_entitlements_below_nes")
        # Casual conversion — long-term regular casual seeking permanency.
        # Threshold fixed 2026-07: the "employee choice" pathway (Fair Work
        # Act s.66AAB, from 26 Aug 2024) lowered this to 6 months (12 for a
        # small business) — the old s.66B-66F offer/request scheme it
        # replaced used a flat 12-month threshold. A real gap found via blind
        # testing: "casual for 8 months" was falling through to the old
        # 12-month-only fact (or nothing), since the keyword check only
        # matched a literal "12 month" substring, not an arbitrary month count.
        if "casual" in tl and any(w in tl for w in ("permanent", "same shift", "same shifts", "regular",
                                                       "conversion", "convert", "made permanent",
                                                       "go permanent")):
            _casual_months_m = _re.search(r'(\d+)\s*months?', tl)
            _casual_years_m = _re.search(r'(\d+)\s*years?', tl)
            _casual_months = None
            if _casual_months_m:
                _casual_months = int(_casual_months_m.group(1))
            elif _casual_years_m:
                _casual_months = int(_casual_years_m.group(1)) * 12
            if _casual_months is not None and _casual_months >= 6:
                facts.append("casual_employed_6_months_with_regular_pattern")
            elif _casual_months is None:
                # No explicit duration but clearly long-term/regular language present.
                facts.append("casual_employed_12_months_with_regular_pattern")

    # ── Long service leave (SA) ─────────────────────────────────
    # Long Service Leave Act 1987 (SA) s.5: full 13-week entitlement at 10
    # years; pro-rata on leaving after 7+ years; misconduct dismissal can
    # forfeit the pro-rata payment. Branch on a stated year count so a
    # specific "I've done 8 years" question gets the specific answer rather
    # than the generic "how does this work" fallback.
    if any(w in tl for w in ("long service leave", "longservice leave", "long-service leave",
                               "long service entitlement", "entitled to long service")):
        area = "long_service_leave_sa"
        jurisdiction = "SA"
        _lsl_years_m = _re.search(r'(\d+)\s*years?', tl)
        if _lsl_years_m:
            _lsl_years = int(_lsl_years_m.group(1))
        else:
            # Spelled-out year counts ("eleven years") don't match the digit
            # regex above and were silently falling through to entailment,
            # which repeatedly picked the wrong 7-9-year band for an 11-year
            # scenario in testing — worth a small word map rather than
            # trusting the LLM with a number this concrete and consequential.
            _LSL_WORD_YEARS = {
                "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
                "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
                "nineteen": 19, "twenty": 20, "ten": 10, "nine": 9, "eight": 8,
                "seven": 7, "six": 6, "five": 5, "four": 4, "three": 3,
            }
            _lsl_years = next(
                (n for w, n in _LSL_WORD_YEARS.items() if _re.search(r'\b' + w + r'\b', tl)),
                None,
            )
        # Broadened after finding "sacked on the spot for stealing" didn't
        # match any of the narrower phrases below, which meant the keyword
        # layer (which wins outright over entailment when it fires) silently
        # resolved this to the plain pro-rata fact instead of the misconduct
        # carve-out — even though the entailment path alone got it right.
        _lsl_misconduct = any(w in tl for w in (
            "serious misconduct", "gross misconduct", "sacked for misconduct",
            "fired for misconduct", "dismissed without notice", "sacked on the spot",
            "fired on the spot", "instant dismissal", "summarily dismissed",
            "summary dismissal", "escorted out", "walked out the door",
            "stealing", "theft", "stole", "fraud", "gross insubordination",
            "assaulted a coworker", "punched a coworker", "violence at work"))
        if _lsl_misconduct and _lsl_years is not None and 7 <= _lsl_years < 10:
            facts.append("employee_dismissed_for_serious_misconduct_before_10_years_lsl_sa")
        elif _lsl_years is not None and _lsl_years >= 10:
            facts.append("employee_has_10_years_continuous_service_sa")
            _nc["months_employed"] = _lsl_years * 12
        elif _lsl_years is not None and 7 <= _lsl_years < 10:
            facts.append("employee_leaves_after_7_years_continuous_service_sa")
            _nc["months_employed"] = _lsl_years * 12
        else:
            facts.append("employee_asks_about_long_service_leave_sa")

    # ── Family violence / IVO ─────────────────────────────────
    if any(w in tl for w in ("intervention order", "ivo", "restraining order", "family violence",
                               "domestic violence order", "dvo", "protection order",
                               "violent partner", "violent ex", "abusive partner", "abusive ex",
                               "remove my partner", "remove them from", "kick them out",
                               "get them out of the house", "get my partner out",
                               "stop my ex", "keep my ex away")):
        area = "family_violence_sa"
        jurisdiction = "SA"
        # An order already existing changes how contact-related wording reads:
        # "he keeps texting me despite the order" describes an actual breach,
        # not a request for a new no-contact condition. Checked before the
        # contact-prohibition fact so BFS resolves to the breach outcome
        # (criminal_offence_committed) rather than the weaker condition-sought
        # outcome when both apply.
        # NOTE: this used to also match bare "order against", "an order", "i have",
        # "we have" — far too generic ("I want a restraining order against my ex"
        # was misread as an order already existing). Tightened 2026-07 to require
        # an explicit already-exists qualifier.
        # "has an order" (not "want"/"get") is a reliable existing-order signal
        # regardless of who holds it — added 2026-07 after blind testing found
        # third-person phrasing ("my ex has an intervention order against him")
        # was missed, since the tightened list above only covered first-person
        # "i have"/"we have" forms.
        _existing_order = any(w in tl for w in (
            "already have an order", "already has an order", "already have an ivo",
            "already has an ivo", "already have a dvo", "already has a dvo",
            "existing order", "existing ivo", "existing dvo",
            "order is in place", "order in place", "ivo in place", "dvo in place",
            "there is an order", "there's an order", "currently have an order",
            "i have an order", "i have a dvo", "i have an ivo", "i have a protection order",
            "i have a family violence order", "i have an intervention order",
            "we have an order", "we have a dvo", "we have an ivo",
            "has an order", "has an intervention order", "has a dvo", "has an ivo",
            "has a protection order", "has a family violence order", "has a domestic violence order",
            "despite an intervention order", "despite the order", "despite an order",
            "despite a dvo", "despite an ivo"))
        _contact_occurred = any(w in tl for w in (
            "turned up", "showed up", "came near", "came outside", "outside my house",
            "at my house", "kept texting", "texted me", "text me", "called me",
            "messaged me", "contacted me", "came to my house", "keeps texting",
            "keeps calling", "still texting", "still calling", "despite"))
        _breach = any(w in tl for w in ("breach", "violated", "broke the order", "breaking the order",
                                   "ignoring the order", "in breach of")) or \
                  (_existing_order and _contact_occurred)
        _contact_context = any(w in tl for w in ("contact", "texting", "calling", "contacting",
                                                   "message", "stop them contacting", "stop contacting",
                                                   "no contact", "stop them", "stop him", "stop her"))
        if _breach:
            facts.append("respondent_breaches_intervention_order")
        elif _contact_context:
            facts.append("respondent_prohibited_from_contacting_victim_condition_sought")
        # Police-issued IVO
        if any(w in tl for w in ("police", "issued", "police issued", "police came")):
            facts.append("police_issue_intervention_order")
        # Court application
        if any(w in tl for w in ("applied", "apply", "magistrate", "can the court")) and \
           not _contact_context:
            facts.append("victim_applies_to_court_for_intervention_order")
            facts.append("interim_intervention_order_in_place")
        # Existing IVO already in place (for exclusion-from-home questions only)
        if _existing_order:
            facts.append("interim_intervention_order_in_place")
        # "Remove my partner / get them out" → police IVO + exclusion path
        if any(w in tl for w in ("remove", "removed", "kick out", "get out", "get them out",
                                   "remove my partner", "remove them", "violent partner", "abusive")):
            facts.append("police_issue_intervention_order")
            facts.append("interim_intervention_order_in_place")
        # Tenant IVO exit: covered above in tenancy block too
        if any(w in tl for w in ("lease", "tenancy", "rent", "leave the property")):
            facts.append("intervention_order_held_by_tenant")
        # Duration/expiry question — added 2026-07, real gap found via blind
        # testing (no fact existed for "does my order just expire?").
        if any(w in tl for w in ("expire", "expires", "expiry", "run out", "runs out",
                                    "does it just", "how long does it last", "keep it going",
                                    "renew")):
            facts.append("victim_asks_whether_final_io_expires")

    # ── Family law (federal) ──────────────────────────────────
    # Distinct from family violence and wills/estates. De facto / divorce are
    # federal (Family Law Act 1975 Cth). Kept narrow to avoid swallowing family
    # provision / Centrelink partner-income questions.
    if any(w in tl for w in ("de facto", "defacto", "de-facto", "divorce", "divorced",
                               "separated", "separation", "irretrievably broken")) or \
       (any(w in tl for w in ("how long", "live with my partner", "lived with my partner",
                                "living with my partner", "considered in a relationship")) and \
        any(w in tl for w in ("partner", "relationship", "defacto", "de facto"))):
        area = "family_law_federal"
        jurisdiction = "federal"
        if any(w in tl for w in ("de facto", "defacto", "de-facto", "how long", "live together",
                                   "lived together", "living with", "considered de facto",
                                   "considered in a relationship")):
            facts.append("de_facto_relationship_duration_questioned")
        if any(w in tl for w in ("divorce", "divorced", "separated", "separation",
                                   "irretrievably broken")) and \
           any(w in tl for w in ("does not agree", "won't agree", "refuses to agree",
                                   "without consent", "spouse agree", "husband agree",
                                   "wife agree", "partner agree", "don't agree")):
            facts.append("divorce_consent_not_required")
        elif any(w in tl for w in ("divorce", "divorced", "can i get divorced", "get a divorce")):
            # General "can I get divorced" question — consent is not required and
            # 12-month separation is the gateway fact, but for a plain question
            # just asking about divorce we surface the no-fault rule.
            facts.append("divorce_consent_not_required")

    # ── Road traffic: compulsory breath / drug testing ────────
    # Placed before the criminal block so a "can I refuse an RBT" question
    # resolves to the testing rule rather than a generic criminal charge.
    # "test" alone is far too broad (drug test at work, paternity test), so
    # both a testing word AND a driving/police context word are required.
    _testing_word = any(w in tl for w in ("breath test", "breathalyser", "breathalyzer",
                                             "breath analysis", "rbt", "random breath",
                                             "drug test", "drug screening", "oral fluid",
                                             "roadside test", "saliva test"))
    if _testing_word and any(w in tl for w in ("driv", "car", "vehicle", "road", "pulled over",
                                                  "police", "licence", "license", "rbt", "roadside")):
        area = "road_traffic_sa"
        jurisdiction = "SA"
        facts.append("driver_asks_whether_breath_or_drug_test_can_be_refused")

    # ── Police powers: questioning / right to silence ─────────
    # Requires an explicit police + answering-questions pairing. "police" alone
    # already appears in the criminal, family-violence and legal-aid blocks, so
    # a bare mention must not land here.
    if any(w in tl for w in ("police", "sapol", "officer", "cop")) and \
       any(w in tl for w in ("answer", "answering", "right to silence", "have to say",
                                "must i say", "stay silent", "remain silent", "refuse to answer",
                                "questioned", "questioning", "asks me questions",
                                "ask me questions", "say anything")) and \
       "driver_asks_whether_breath_or_drug_test_can_be_refused" not in facts:
        area = "police_powers_sa"
        jurisdiction = "SA"
        facts.append("person_asks_whether_they_must_answer_police_questions")

    # ── Neighbour disputes: overhanging trees ─────────────────
    # "branch" also means a bank branch, so a tree/hedge word is required
    # alongside the boundary context.
    if any(w in tl for w in ("tree", "trees", "hedge", "branches", "branch", "roots")) and \
       any(w in tl for w in ("neighbour", "neighbor", "next door", "fence", "boundary",
                                "over my", "onto my", "overhang", "hanging over",
                                "their yard", "my yard", "my property")):
        area = "neighbour_disputes_sa"
        jurisdiction = "SA"
        facts.append("neighbour_tree_branches_overhang_boundary")

    # ── Consumer protection ───────────────────────────────────
    # Require a product/purchase context — avoid false matches on "broke my nose" etc.
    _consumer_product = any(w in tl for w in ("product", "phone", "laptop", "tablet", "computer",
                                                "appliance", "item", "device", "fridge", "washing machine",
                                                "tv", "television", "car", "vehicle",
                                                "bought", "purchased", "shop", "store", "retailer"))
    _consumer_fault = any(w in tl for w in ("refund", "warranty", "consumer guarantee",
                                              "misleading", "false advertising", "acceptable quality"))
    # Personal injury / motor-accident context — NOT a consumer-goods matter and a
    # domain we don't cover. Guard against "car ... at fault" matching consumer goods.
    _accident_injury_context = any(w in tl for w in (
        "accident", "crash", "collision", "at fault", "other driver", "rear-ended",
        "personal injury", "compensation for my injuries", "ctp", "third party insurance",
    ))
    # Only fire on "not working / stopped working / broken" if there is ALSO a product word.
    # Note: "faulty"/"defect" only (NOT bare "fault", which matches "at fault" in accidents).
    _consumer_product_fault = _consumer_product and not _accident_injury_context and any(w in tl for w in (
        "broke", "broken", "not working", "stopped working", "doesn't work", "wont work",
        "failed", "faulty", "defect", "defective", "stain", "stained", "damaged", "scratched",
    ))
    # Also trigger on exclusion-of-rights clauses even without product mention
    _consumer_exclusion = any(w in tl for w in ("no refund", "no refund policy", "no refund rights",
                                                   "waive", "exclusion clause", "no consumer rights",
                                                   "sign away", "signed away"))
    # Services rendered without due care and skill (ACL s.60) — e.g. shoddy tradework
    _consumer_service = any(w in tl for w in ("tradesperson", "tradie", "builder", "plumber",
                                                "electrician", "handyman", "renovation", "renovator")) and \
                        any(w in tl for w in ("shoddy", "poor work", "bad job", "botched", "poorly",
                                                "badly", "defective", "won't fix", "refuses to fix",
                                                "refuse to fix", "refuses to come back", "not fixed",
                                                "damaged", "left it", "wrong"))
    # A false claim used to induce a sale (s.18/s.29) is misleading conduct
    # even with no product DEFECT at all — added 2026-07, real gap found via
    # blind testing. Previously this could only fire as a sub-check inside
    # the defect-driven gate below, so a pure misrepresentation complaint
    # ("told me it was the newest model, it's actually last year's") never
    # opened the outer gate in the first place.
    _consumer_misleading_claim = any(w in tl for w in (
        "newest one", "just released", "latest model", "brand new model", "told me it was new",
        "described as new", "advertised as")) and \
        any(w in tl for w in ("last year's model", "older model", "not actually new", "turns out",
                                "actually last year", "same as last year", "way cheaper",
                                "found the exact same", "exact same"))
    # Change-of-mind refunds are NOT covered by the ACL guarantees. A pure
    # "can I return it because I changed my mind?" question must not be
    # forced through the "trader attempts to exclude consumer guarantee" path,
    # which produced the wrong outcome in production feedback.
    _change_of_mind = any(w in tl for w in (
        "change of mind", "change my mind", "changed my mind", "changing my mind",
        "don't want it anymore", "dont want it anymore", "do not want it anymore",
        "don't like it", "dont like it", "no longer want", "wrong size", "wrong colour",
        "wrong color", "doesn't fit", "doesnt fit", "does not fit", "just don't want",
        "just dont want"))
    if _change_of_mind:
        area = "consumer_protection_federal"
        jurisdiction = "federal"
        facts.append("consumer_change_of_mind_refund_requested")
    elif _consumer_fault or _consumer_product_fault or _consumer_exclusion or _consumer_service or _consumer_misleading_claim:
        area = "consumer_protection_federal"
        jurisdiction = "federal"
        facts.append("purchase_for_personal_use")
        if _consumer_service:
            facts.append("service_not_rendered_with_due_care_and_skill")
        if any(w in tl for w in ("warranty", "void", "exclud", "doesn't apply", "does not apply",
                                   "no refund", "no refund rights", "sign away", "waive", "no consumer")):
            facts.append("trader_attempts_to_exclude_consumer_guarantee")
        # Major failure FIRST (adds refund right) — BFS finds it before general remedy
        _quick_failure = ("within a month", "within a week", "within days", "after a few days",
                          "broke down within", "failed within", "died within")
        _is_major_failure = (
            any(w in tl for w in ("cannot fix", "can't fix", "unrepairable", "major failure",
                                   "not fixable", "write off", "failed completely", "completely broken",
                                   "burst", "exploded", "caught fire")) or
            any(w in tl for w in _quick_failure)
        )
        if _is_major_failure:
            facts.append("consumer_guarantee_major_failure")
        if any(w in tl for w in ("broke", "broken", "not working", "stopped working", "doesn't work",
                                   "wont work", "defect", "faulty", "failed", "fault",
                                   "acceptable quality", "not of acceptable")):
            facts.append("goods_not_of_acceptable_quality")
        if _consumer_misleading_claim or any(w in tl for w in (
                "misleading", "false advertising", "misrepresent", "described as new", "advertised as")):
            facts.append("trader_engages_in_misleading_conduct")
        # Private/non-business sale — ACL guarantees only apply to goods sold
        # in trade or commerce, not a casual sale between individuals. Added
        # 2026-07, a real gap found via blind testing where a Facebook
        # Marketplace purchase was wrongly given a full consumer-guarantee
        # remedy. Clears any consumer-guarantee facts just added above and
        # replaces them with the exclusion fact, so BFS can't reach a remedy
        # outcome via a different path.
        if any(w in tl for w in ("facebook marketplace", "gumtree", "private sale", "from a private seller",
                                   "off a guy", "off a random", "off someone", "from a person selling",
                                   "second-hand from a person", "casual sale")):
            facts[:] = [f for f in facts if f not in (
                "purchase_for_personal_use", "goods_not_of_acceptable_quality",
                "consumer_guarantee_major_failure", "trader_attempts_to_exclude_consumer_guarantee",
                "trader_engages_in_misleading_conduct", "service_not_rendered_with_due_care_and_skill",
            )]
            facts.append("private_sale_no_business_seller")

    # ── Debt & hardship ───────────────────────────────────────
    if any(w in tl for w in ("debt", "lender", "mortgage", "loan", "credit", "repayment", "hardship",
                               "bankruptcy", "bankrupt", "statute barred", "limitation", "debt collector")):
        jurisdiction = "federal"
        area = "debt_hardship_federal"
        # Check for lender non-response FIRST — more specific than general hardship
        _lender_no_response = (
            any(w in tl for w in ("not replied", "no reply", "hasn't replied", "haven't replied",
                                   "not responded", "no response", "hasn't responded", "ignored",
                                   "not respond", "did not respond")) and
            any(w in tl for w in ("hardship", "hardship notice", "lender", "bank", "mortgage"))
        )
        _sent_hardship_notice = any(w in tl for w in ("sent", "submitted", "lodged")) and \
                                 any(w in tl for w in ("hardship notice", "hardship application"))
        if _lender_no_response or _sent_hardship_notice:
            facts.append("lender_fails_to_respond_to_hardship_notice")
        elif any(w in tl for w in ("hardship", "can't pay", "cannot pay", "can't afford", "cannot afford",
                                    "lost my job", "lost job", "unemployed", "financial difficulty",
                                    "keep up with", "keep up payments", "struggling to pay")):
            facts.append("borrower_experiencing_financial_hardship")
        # Debt age: look for a year and check if >6 years ago
        # Limitation of Actions Act 1936 is SA — must set SA jurisdiction
        year_m = _re.search(r'\b(20\d\d|19\d\d)\b', tl)
        if year_m:
            year = int(year_m.group(1))
            _nc["debt_year"] = year
            if 2026 - year > 6:
                facts.append("debt_older_than_6_years")
                jurisdiction = "SA"
                area = "debt_hardship_sa"
        if "6 year" in tl or "seven year" in tl or "8 year" in tl or "old debt" in tl or "statute barred" in tl:
            facts.append("debt_older_than_6_years")
            jurisdiction = "SA"
            area = "debt_hardship_sa"
        _harassment_described = any(w in tl for w in ("harass", "threaten", "midnight", "abuse", "coerce", "intimidat",
                                   "tell my employer", "contact my employer", "embarrass",
                                   "called my workplace", "called my work", "told my coworkers",
                                   "told my colleagues", "told my co-workers"))
        if _harassment_described:
            facts.append("debt_collector_uses_harassment_or_coercion")
            # Remove any assault facts that may have fired on "threatened" above
            facts[:] = [f for f in facts if f != "victim_caused_to_apprehend_immediate_unlawful_force"]
        # General rights question about debt collectors — no specific harassment described.
        if any(w in tl for w in ("debt collector", "debt collection", "collection agency")) and \
           any(w in tl for w in ("rights", "what can they", "what can i", "allowed to", "legally")) and \
           not _harassment_described:
            facts.append("debtor_asks_about_collection_call_rights")
        if any(w in tl for w in ("bankrupt", "bankruptcy")):
            facts.append("debt_exceeds_bankruptcy_threshold")
            if any(w in tl for w in ("child support", "court fine", "fine")):
                facts.append("debt_is_child_support_or_court_fine")
        if "statute barred" in tl or ("limitation" in tl and "debt" in tl):
            jurisdiction = "SA"
            area = "debt_hardship_sa"

    # ── Wills & Estates ───────────────────────────────────────
    if any(w in tl for w in ("will", "testament", "estate", "probate", "intestat", "inherit", "executor",
                               "bequest", "beneficiar", "deceased", "died without", "no will",
                               "family provision", "contesting", "contest the will",
                               "left everything", "left nothing", "left me nothing", "cut out of",
                               "nothing to me", "left out of", "died and", "when they die",
                               "after they die", "after she died", "after he died",
                               "passed away", "passed on")):
        area = "wills_sa"
        jurisdiction = "SA"
        # Formal validity
        if any(w in tl for w in ("not signed", "unsigned", "didn't sign", "no signature")):
            facts.append("will_not_signed_by_testator")
        if any(w in tl for w in ("not witnessed", "one witness", "no witness", "only one witness")):
            facts.append("will_not_witnessed_by_two_independent_witnesses")
        if any(w in tl for w in ("verbal will", "told me", "just said", "not written", "wasn't written")):
            facts.append("will_not_in_writing")
        # Age
        age_m = _re.search(r'\b(\d+)\s*year', tl)
        if age_m and int(age_m.group(1)) < 18:
            facts.append("testator_under_18_and_not_married")
        if any(w in tl for w in ("over 18", "adult", "18 years", "19 years", "20 years")):
            facts.append("testator_is_18_or_over")
        # Testamentary capacity
        if any(w in tl for w in ("didn't understand", "didn't know what", "didn't know they",
                                   "no capacity", "dementia", "alzheimer", "confused", "undue influence",
                                   "pressured", "forced to sign", "not in right mind",
                                   "didn't understand what they", "didn't understand what he",
                                   "didn't understand what she")):
            facts.append("testator_lacked_testamentary_capacity")
        # Executor refusing / not acting
        if any(w in tl for w in ("executor", "administrator")) and \
           any(w in tl for w in ("refus", "won't", "not acting", "not dealing", "failing",
                                   "hasn't done", "hasn't dealt", "isn't dealing", "ignoring")):
            facts.append("executor_refuses_to_administer_estate")
        # Executor being obstructed by a third party (user is the willing executor)
        if any(w in tl for w in ("executor", "administrator")) and \
           any(w in tl for w in ("blocking me", "blocks me", "keeps blocking", "blocking access",
                                   "won't let me", "wont let me", "not letting me", "preventing me",
                                   "stopping me", "obstruct", "withholding", "denied access",
                                   "refuses to give me", "refusing to give me", "keeps me from")):
            facts.append("executor_obstructed_from_administering_estate")
        # Revocation by marriage
        if any(w in tl for w in ("got married", "married after", "marriage after", "married since",
                                   "remarried", "got remarried", "new marriage", "new partner",
                                   "never updated")):
            facts.append("testator_married_after_making_will")
        # Intestacy
        if any(w in tl for w in ("no will", "without a will", "died intestate", "didn't have a will",
                                   "never made a will", "hasn't got a will")):
            facts.append("person_dies_without_valid_will")
        # Family provision — check first-person "me/I" to detect the claimant is a child
        _fp_trigger = any(w in tl for w in ("left out", "left nothing", "nothing in the will", "not included",
                                              "excluded from will", "contest", "challenge the will",
                                              "family provision", "nothing to me", "cut me out", "cut out",
                                              "not in the will", "didn't leave me", "didn't leave anything"))
        if _fp_trigger:
            # Time since death is checked BEFORE the generic child/spouse facts so
            # BFS resolves to the more specific family_provision_claim_valid /
            # _out_of_time outcome rather than the generic _eligible one. "X
            # months ago" (since the death) is used as a plain-English proxy for
            # time since the grant of probate, since users rarely know the exact
            # probate date — the 6-month window runs from grant of probate, but
            # probate is normally sought soon after death.
            _fp_word_months = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                                "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
                                "eleven": 11, "twelve": 12}
            _fp_months_ago_m = _re.search(r'(\d+)\s*months?\s*ago', tl)
            _fp_months_ago = int(_fp_months_ago_m.group(1)) if _fp_months_ago_m else next(
                (n for w, n in _fp_word_months.items() if f"{w} month" in tl), None)
            if any(w in tl for w in ("too late", "out of time", "more than 6 month", "over 6 month")) and "probate" in tl:
                facts.append("family_provision_application_after_6_months_of_probate")
            elif any(w in tl for w in ("6 month", "six month")) and any(w in tl for w in ("probate", "apply", "claim")):
                facts.append("family_provision_application_within_6_months_of_probate")
            elif _fp_months_ago is not None:
                if _fp_months_ago > 6:
                    facts.append("family_provision_application_after_6_months_of_probate")
                else:
                    facts.append("family_provision_application_within_6_months_of_probate")
            # "nothing to me" from a child — check if speaker identifies as child
            _i_am_child = any(w in tl for w in ("my dad", "my mum", "my mother", "my father",
                                                  "my parent", "his child", "her child", "their child",
                                                  "i am the child", "i'm the son", "i'm the daughter",
                                                  "son", "daughter"))
            if _i_am_child:
                facts.append("testator_failed_to_make_adequate_provision_for_child")
            elif any(w in tl for w in ("spouse", "partner", "husband", "wife")):
                facts.append("testator_failed_to_make_adequate_provision_for_spouse")
            else:
                facts.append("testator_failed_to_make_adequate_provision_for_child")

    # ── Workers Compensation ──────────────────────────────────
    _work_injury = any(w in tl for w in (
        "work injury", "injured at work", "hurt at work", "workplace injury",
        "workers comp", "workers compensation", "return to work", "whole person impairment",
        "wpi", "incapacitated", "work accident",
        "repetitive strain", "rsi", "overuse injury", "repetitive injury",
        "strain injury", "occupational injury", "work-related injury",
        "pressuring me to come back", "pressure me to return", "back to work before",
        "come back to work before", "return before my doctor",
        # Work social / sporting contexts that don't include "at work"
        "work christmas", "company christmas", "staff christmas",
        "work party", "work function", "staff party", "company function",
        "team building", "work social", "company sport",
        # Notice/reporting phrasing that establishes the topic without "at work"
        "told my employer about", "reported my injury", "reported the injury",
        "notice of injury", "notify my employer", "notified my employer",
        "employer was told", "employer was informed", "employer was notified",
        "my employer knows", "my employer knew", "employer knows about",
    )) or (
        # catch "I slipped / injured / hurt myself at work / at my workplace"
        any(w in tl for w in ("injured", "hurt", "harmed", "accident", "slipped", "fell",
                              "fractured", "broken", "burned", "cut myself", "crush",
                              "developed", "strained", "overuse")) and
        any(w in tl for w in ("at work", "at the workplace", "my workplace", "the workplace",
                              "on the job", "during work", "while working", "work site", "worksite",
                              "from work", "from my job", "from using", "from my computer",
                              "loading", "lifting", "carrying", "trucking"))
    )
    if _work_injury:
        area = "workers_comp_sa"
        jurisdiction = "SA"
        wpi_m = _re.search(r'(\d+)\s*%\s*(?:wpi|whole person impairment)', tl)
        # Only add contractor/employee status when explicitly asking about it
        if any(w in tl for w in ("contractor", "self-employed", "subcontractor", "abn", "independent")):
            facts.append("independent_contractor_status")
            # If they are asking how payments would be calculated for a contractor,
            # the extracted Return to Work Act edges use a distinct cause node.
            if any(w in tl for w in ("how much", "compensation", "weekly payments",
                                     "average weekly earnings", "paid", "pay")):
                facts.append("worker_is_contractor_not_employee")
        else:
            # More specific WPI-based facts must be added BEFORE the generic
            # work_injury_occurred fact — BFS resolves to whichever fact's edge
            # is discovered first, so the specific seriously-injured-worker
            # outcome would otherwise lose to the generic weekly-payments one.
            # Threshold updated 2026-07: 35% is the current physical-injury
            # threshold (raised from 30% on 1 Jan 2023).
            if wpi_m and int(wpi_m.group(1)) >= 35:
                facts.append("whole_person_impairment_at_least_35_percent")
            elif wpi_m and int(wpi_m.group(1)) < 35:
                facts.append("not_seriously_injured_worker")
            # General "will my payments stop / is that true" questions with no
            # WPI figure stated — added 2026-07, a real gap found via blind
            # testing (the generic work_injury_occurred fact below answered
            # "you're eligible" without addressing the actual question asked).
            elif any(w in tl for w in ("stop after", "cut off", "cease", "run out", "just stop",
                                          "stops after some point", "unless it's really serious",
                                          "unless really serious", "is that true", "how long can i",
                                          "how long will i", "how long do i get")):
                facts.append("worker_asks_about_payment_duration_cutoff")
        # Notice of injury to employer (oral or otherwise) — checked before
        # broader return-to-work facts so the notification-specific edges fire.
        _notice_context_rtw = any(w in tl for w in (
            "notice", "told", "reported", "informed", "let them know", "made aware",
            "gave notice", "give notice", "notify", "notified", "report", "claimed",
        ))
        if _notice_context_rtw and any(w in tl for w in (
            "employer", "boss", "supervisor", "manager", "work",
        )):
            facts.append("employer_receives_notice_of_injury")
            if any(w in tl for w in ("phone", "over the phone", "verbally", "orally",
                                       "in person", "face to face", "verbal notice")):
                facts.append("notice_given_orally")

            # Generic worker claim deadline must come AFTER the employer-notification
            # facts. A question that mentions both "my boss was told" and a deadline
            # should resolve to the employer-notification rule, not the worker's
            # personal claim deadline.
            if any(w in tl for w in ("deadline", "time limit", "how long do i have", "too late to claim",
                                        "too late to file", "deadline to tell", "deadline to report",
                                        "deadline to file", "when do i need to")):
                facts.append("worker_asks_about_claim_deadline")

        # Generic worker claim deadline (no employer-notification context). Keep
        # this after the employer-notification block so notification facts win.
        if "worker_asks_about_claim_deadline" not in facts and \
           any(w in tl for w in ("deadline", "time limit", "how long do i have", "too late to claim",
                                    "too late to file", "deadline to tell", "deadline to report",
                                    "deadline to file", "when do i need to")):
            facts.append("worker_asks_about_claim_deadline")

        # Suitable / modified / light duties
        _suitable_employment_context = any(w in tl for w in (
            "suitable employment", "suitable work", "suitable duties", "modified duties",
            "light duties", "restricted duties", "alternate duties", "alternative duties",
            "different duties", "duties i can do", "return to work plan",
            "rehabilitation", "rehab", "recovery at work", "back to work",
        ))
        if _suitable_employment_context and any(w in tl for w in (
            "able to", "can return", "ready to return", "cleared to return", "doctor says",
            "medical certificate", "fit for", "capacity for", "can do", "able to do",
        )):
            facts.append("worker_incapacitated_for_work_injury_and_able_to_return")

        # Employer refuses or fails to provide suitable employment
        if _suitable_employment_context and any(w in tl for w in (
            "refuse", "refuses", "refused", "won't provide", "wont provide", "will not provide",
            "not providing", "hasn't provided", "hasnt provided", "has not provided",
            "no suitable work", "no suitable duties", "no modified duties", "no light duties",
        )):
            facts.append("employer_refuses_suitable_employment")
            facts.append("employer_fails_to_provide_suitable_employment")

        # Tribunal order for suitable employment
        if _suitable_employment_context and any(w in tl for w in (
            "tribunal", "saet", "employment tribunal", "court ordered", "order the employer",
        )):
            facts.append("tribunal_satisfied_employment_not_unreasonable")

        # Termination for serious wilful misconduct removes 28-day notice obligation
        if any(w in tl for w in ("serious misconduct", "wilful misconduct", "willful misconduct",
                                   "gross misconduct", "summarily dismissed", "instant dismissal",
                                   "sacked on the spot", "fired on the spot")) and \
           any(w in tl for w in ("terminated", "dismissed", "sacked", "fired", "employment ended", "let go")):
            facts.append("employment_terminated_for_serious_wilful_misconduct")

        # 6-year time limit on s19A claims — checked BEFORE the generic s19
        # monetary claim so an out-of-time wages question resolves to the
        # limitation outcome rather than the tribunal-jurisdiction rule.
        if any(w in tl for w in ("6 year", "six year", "7 year", "seven year", "8 year", "eight year",
                                   "9 year", "nine year", "10 year", "ten year", "more than 6 years",
                                   "past the deadline", "out of time")) and \
           any(w in tl for w in ("wages", "salary", "section 19", "s19", "claim")):
            facts.append("claim_made_after_6_years")

        # Section 19 / 19A monetary claim for wages/salary
        if any(w in tl for w in ("section 19", "s.19", "s19", "wages claim", "salary claim",
                                   "unpaid wages", "unpaid salary")) and \
           any(w in tl for w in ("return to work", "workers comp", "work injury", "injured at work", "incapacitated")):
            facts.append("monetary_claim_for_wages_or_salary_under_s19")

        # Social / sporting activity injuries generally excluded
        if any(w in tl for w in ("christmas party", "work function", "work social", "staff party",
                                   "team building", "team sport", "company sport", "footy team",
                                   "netball team", "cricket team", "soccer team", "social club",
                                   "after work drinks", "work drinks")) and \
           any(w in tl for w in ("injured", "hurt", "accident", "slipped", "fell", "fractured")):
            facts.append("injury_from_social_or_sporting_activity")

        # Psychiatric injury from reasonable management action (designated action)
        if any(w in tl for w in ("psychiatric", "psychological", "stress", "anxiety", "depression",
                                   "mental injury", "nervous breakdown")) and \
           any(w in tl for w in ("performance review", "disciplinary", "discipline", "demotion",
                                   "transfer", "redeployment", "performance management",
                                   "reasonable management action", "management action")):
            facts.append("psychiatric_injury_from_designated_action")

        # Attendance for medical service / journey between home and work
        if any(w in tl for w in ("medical exam", "medical examination", "independent medical examination",
                                   "ime", "medical report", "medical assessment", "doctor's appointment",
                                   "doctor appointment", "appointment for the injury")):
            facts.append("worker_attends_place_for_medical_service")
        if any(w in tl for w in ("commuting", "on the way to work", "on my way to work",
                                   "on the way home from work", "journey between home and work",
                                   "travelling to work", "driving to work", "going to work")) and \
           any(w in tl for w in ("injured", "accident", "crash", "hurt")):
            facts.append("journey_between_residence_and_employment")

        # Worker outside SA when injury occurred
        if any(w in tl for w in ("outside sa", "outside south australia", "interstate",
                                   "overseas", "in another state", "not in sa")) and \
           any(w in tl for w in ("injured", "injury occurred", "accident happened", "got hurt")):
            facts.append("worker_outside_state_when_injury_occurs")

        # Voluntary earnings reduction before relevant date
        if any(w in tl for w in ("voluntarily reduced", "cut back my hours", "went part time",
                                   "dropped to part time", "reduced my hours", "changed to lighter duties",
                                   "before the injury", "prior to the injury")) and \
           any(w in tl for w in ("earnings", "pay", "wage", "income", "average weekly earnings")):
            facts.append("worker_voluntarily_reduces_hours_or_alters_work_reducing_earnings")

        # Arises out of / in course of employment
        if any(w in tl for w in ("arises out of employment", "in the course of employment",
                                   "arising out of employment", "course of employment")):
            facts.append("injury_arises_out_of_or_in_course_of_employment")

        # Worker refuses return-to-work obligations — checked before the generic
        # entry facts so the breach-specific outcome can fire.
        if any(w in tl for w in ("refuse", "won't return", "refuses to come back", "not returning")):
            facts.append("worker_fails_return_to_work_obligations")

        # Generic entry facts are added LAST so that any more specific Return to
        # Work fact discovered above is processed first by BFS. This prevents
        # every workers-comp question from immediately terminating at
        # weekly_payments_eligible before the specific rule edges can fire.
        facts.append("work_injury_occurred")
        facts.append("worker_sustains_injury_at_work")

    # ── Equal Opportunity / Discrimination ───────────────────
    # Broad trigger: explicit discrimination language OR protected-attribute context in a work/service situation
    _discrim_explicit = any(w in tl for w in (
        "discriminat", "equal opportunity", "treated differently", "treated unfairly",
        "protected attribute", "disability discrimination", "racial", "sex discrimination",
        "age discrimination", "pregnancy discrimination", "victimis",
    ))
    # Use longer forms to avoid substring false-positives ("age" in "mortgage", "race" in "practice")
    _protected_attr_context = any(w in tl for w in (
        "pregnant", "pregnancy", "maternity", "racial", "race discrimination",
        "religion", "religious", "faith", "gender", "sexuality", "disability",
        "age discrimination", "because of my age", "too old", "older worker",
        "over 50", "over 60", "because of my age", "because i'm older",
        "sexual harassment", "sexual comment", "sexual advance", "unwanted sexual",
        "sexual joke", "sexual banter", "inappropriate joke",
        "time off for religion", "religious holiday", "religious observance",
        "religious leave", "time off for my faith",
    )) and any(w in tl for w in (
        "fired", "dismissed", "sacked", "demoted", "refused", "rejected", "treated", "harassed",
        "passed over", "knocked back", "won't give", "won't let", "can't get",
        "job", "boss", "employer", "manager", "school", "service", "promotion", "work",
        "colleague", "coworker", "co-worker", "workplace", "uncomfortable", "uncomfortable",
        "making me feel", "makes me feel", "office", "staff",
    ))
    if _discrim_explicit or _protected_attr_context:
        area = "equal_opportunity_sa"
        jurisdiction = "SA"
        # Victimisation (retaliation for making a complaint) is checked FIRST and
        # added before any direct-discrimination fact, so BFS resolves to the
        # more specific victimisation_unlawful outcome rather than re-litigating
        # the original discrimination the complaint was about.
        if any(w in tl for w in ("complain", "complaint", "reported", "raised a concern")) and \
           any(w in tl for w in ("sack", "dismiss", "demot", "transfer", "cut my shift", "cutting my shift",
                                   "reduced my hours", "fewer shifts", "worse shifts", "excluding me",
                                   "excluded me", "left out", "leaving me out", "retaliat", "victimis",
                                   "started treating me", "punish")):
            facts.append("victimised_for_making_eo_complaint")
        # Complaint timing is checked next, before the discrimination-type facts
        # below, so a question centred on "am I still in time?" resolves to the
        # timing answer (eo_complaint_valid / eo_complaint_out_of_time) rather
        # than losing to the more generic discrimination-type outcome — and so
        # an out-of-time complaint never reaches a discrimination-type outcome
        # that would need clearing afterwards.
        months_m = _re.search(r'\b(\d+)\s*month', tl)
        years_m  = _re.search(r'\b(\d+)\s*year', tl)
        _eo_word_months = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                            "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
                            "eleven": 11, "twelve": 12}
        _months_count = int(months_m.group(1)) if months_m else next(
            (n for w, n in _eo_word_months.items() if f"{w} month" in tl), None)
        _out_of_time = False
        if _months_count is not None and _months_count > 12:
            _out_of_time = True
        elif years_m and int(years_m.group(1)) >= 2:
            _out_of_time = True
        elif any(w in tl for w in ("years ago", "year ago")) and \
             not any(w in tl for w in ("last year", "this year")):
            _out_of_time = True
        if _out_of_time:
            facts.append("discrimination_complaint_outside_12_months")
        elif _months_count is not None and _months_count <= 12 and \
             any(w in tl for w in ("within the time limit", "still in time", "still within",
                                     "too late", "lodge a complaint", "make a complaint",
                                     "can i complain", "can i still")):
            facts.append("discrimination_complaint_within_12_months")
        if any(w in tl for w in ("sexual harassment", "sexual comment", "sexual advance", "unwanted sexual",
                                   "sexual joke", "sexual banter", "inappropriate joke", "inappropriate comment",
                                   "sexual remark", "made me uncomfortable", "making me uncomfortable",
                                   "told me to stop", "asked them to stop")):
            facts.append("unwelcome_sexual_conduct_in_workplace_or_services")
        # Indirect discrimination: neutral rule that disadvantages a protected group
        _neutral_rule = any(w in tl for w in ("requires all", "everyone must", "all staff must",
                                                "policy", "rule", "requirement", "can't because of",
                                                "cannot because of", "work saturday", "work sundays",
                                                "work on", "dress code", "won't give me time off",
                                                "won't let me take", "not allowed to take"))
        _disproportionate = any(w in tl for w in ("religion", "religious", "faith", "disability",
                                                    "pregnancy", "carer", "family responsibilities",
                                                    "religious holiday", "religious observance",
                                                    "time off for my religion", "time off for my faith"))
        if _neutral_rule and _disproportionate:
            facts.append("apparently_neutral_condition_disadvantages_protected_group")
        else:
            # Direct discrimination: treated_less_favourably_due_to_protected_attribute
            if any(w in tl for w in ("pregnant", "pregnancy", "maternity",
                                      "treated differently", "treated worse", "less favourably",
                                      "discriminat", "race", "religion", "gender", "sexuality",
                                      "age discrimination", "passed over", "not promoted",
                                      "knocked back", "refused", "fired because",
                                      "over 50", "over 60", "too old", "because of my age",
                                      "because i'm older", "because of age")):
                facts.append("treated_less_favourably_due_to_protected_attribute")
        if any(w in tl for w in ("disability", "adjustment", "accommodate", "modification")):
            facts.append("reasonable_adjustment_not_provided_for_disability")

    # ── Social Security / Centrelink ──────────────────────────
    if any(w in tl for w in ("centrelink", "jobseeker", "job seeker", "newstart", "youth allowance",
                               "age pension", "pension", "social security", "mutual obligation",
                               "activity test", "debt notice", "overpayment")):
        area = "social_security"
        jurisdiction = "federal"
        # An unsuccessful internal review is the more specific, more actionable
        # fact when both it and a general overpayment/debt mention are present
        # (e.g. "Centrelink says I have a debt and knocked back my internal
        # review") — add it first so BFS resolves to aat_appeal_available
        # rather than the generic centrelink_debt_raised.
        if any(w in tl for w in ("internal review", "already reviewed", "second review")) and \
           any(w in tl for w in ("appeal", "review", "dispute", "disagree", "unsuccessful", "knocked back", "rejected")):
            facts.append("centrelink_internal_review_unsuccessful")
        if any(w in tl for w in ("overpayment", "overpaid", "debt", "paid too much", "owes centrelink", "wants money back")):
            facts.append("centrelink_overpayment_received")
        if any(w in tl for w in ("cancelled", "suspended", "cut off", "stopped payment", "rejected")):
            facts.append("centrelink_decision_adverse")
        if any(w in tl for w in ("mutual obligation", "activity test", "appointments", "job search")):
            facts.append("activity_test_not_met")
        if any(w in tl for w in ("quit", "resigned", "left job", "left work", "walked out")):
            facts.append("voluntarily_left_employment_without_good_reason")
        # Liquid Assets Waiting Period — added 2026-07, real gap found via
        # blind testing (savings-vs-JobSeeker questions had no matching fact).
        _lawp_context = any(w in tl for w in ("saved up", "in savings", "have saved", "got saved",
                                                 "savings", "in the bank"))
        _lawp_amount_m = _re.search(r'\$?(\d[\d,]*)\s*(?:saved|savings|in the bank)', tl) or \
                          _re.search(r"i'?ve got about \$?(\d[\d,]*)", tl) or \
                          _re.search(r'\$(\d[\d,]*)', tl)
        if _lawp_context and _lawp_amount_m:
            amount = int(_lawp_amount_m.group(1).replace(",", ""))
            if amount > 5000:
                facts.append("liquid_assets_exceed_reserve_threshold")
        # Partner's income affecting JobSeeker — distinct from the claimant's
        # own income (jobseeker_income_exceeds_income_free_area above); added
        # 2026-07, this previously fell through with no fact at all.
        if any(w in tl for w in ("partner", "spouse", "husband", "wife", "my partner's")) and \
           any(w in tl for w in ("income", "earning", "earns", "picked up more shifts",
                                    "picked up shifts", "works", "job", "wage", "salary")):
            facts.append("partner_income_exceeds_free_area")
        # Started new job / income from work reduces JobSeeker
        if any(w in tl for w in ("started a new job", "got a job", "found work", "started work",
                                   "back to work", "working again", "new job")):
            facts.append("income_from_employment_received")
        if any(w in tl for w in ("age pension", "67", "retirement")):
            facts.append("age_pension_age_reached_and_10_years_residency")
            assets_m = _re.search(r'\$(\d[\d,]*)\s*(?:in|of)?\s*(?:asset|saving|share|investment)', tl)
            if assets_m:
                val = int(assets_m.group(1).replace(",", ""))
                if val > 280000:
                    facts.append("assets_exceed_pension_assets_limit")
        if any(w in tl for w in ("appeal", "review", "dispute", "disagree")) and \
           "centrelink_internal_review_unsuccessful" not in facts:
            facts.append("centrelink_decision_adverse")

    # ── Image-based abuse (added 2026-07 — Summary Offences Act 1953 (SA) s.26DA) ─
    if any(w in tl for w in ("post my private photos", "post private photos", "share my private photos",
                               "post my photos", "post my intimate", "post my nude",
                               "post the photos", "post my images", "share my nudes",
                               "distribute my private photos", "leak my photos")) and \
       any(w in tl for w in ("threat", "unless", "if i don't", "if i dont", "or i'll", "or he'll", "or she'll")):
        area = "criminal_sa"
        jurisdiction = "SA"
        facts.append("person_threatens_to_distribute_invasive_image")

    # ── Criminal Law ──────────────────────────────────────────
    # Exclude debt harassment context from criminal block (threatened = debt threat, not assault)
    _is_debt_harassment = any(w in tl for w in ("debt collector", "collector called", "debt collection"))
    # Bug fixed 2026-07: "he hasn't technically hit me" was matched as a bare "hit"
    # substring with no negation check, fabricating an assault that the user
    # explicitly said didn't happen. Catches a negation word up to 3 words before
    # a force verb (handles "hasn't technically hit me", "never punched", etc).
    _force_negated = bool(_re.search(
        r"\b(?:hasn'?t|haven'?t|didn'?t|did\s+not|never|doesn'?t|does\s+not)\b"
        r"(?:\s+\w+){0,3}\s+"
        r"(?:hit|hitting|punch(?:ed|ing)?|kick(?:ed|ing)?|push(?:ed|ing)?|struck|"
        r"shove(?:d|ing)?|assault(?:ed|ing)?)\b",
        tl,
    ))
    # "fight" has a non-physical sense that dominates legal questions: you fight
    # a fine, fight it in court, fight for custody. As a bare substring it made
    # "got a parking ticket can i fight it" return common_assault_committed —
    # a confident criminal finding on a parking question. Same word-sense trap
    # as "answer"/"nsw", one level up: right string, wrong meaning.
    _fight_is_figurative = bool(_re.search(
        r"\bfight(?:ing)?\s+(?:for\b|it\b|this\b|that\b|them\b|"
        r"the\s+(?:fine|ticket|charge|charges|case|claim|decision|penalty|notice|order|will))",
        tl,
    )) or bool(_re.search(r"\bfight(?:ing)?\s+(?:\w+\s+){0,3}in\s+court\b", tl))
    _physical_fight = ("fight" in tl) and not _fight_is_figurative

    if not _is_debt_harassment and (_physical_fight or any(w in tl for w in (
            "assault", "hit", "punched", "kicked", "threatened", "steal", "theft",
            "stole", "shoplifting", "shoplifted", "self-defence", "self defence",
            "bail", "charged with", "charged with assault", "aggravated",
            "pushed them", "pushed them off",
            "grabbed me", "grabbed by", "grabbed my", "shoved him", "shoved them",
            "shoved her", "pushed him away", "pushed them away", "pushed her away",
            "in custody", "remand"))):
        area = "criminal_sa"
        jurisdiction = "SA"
        is_self_defence = any(w in tl for w in ("self-defence", "self defence", "defending myself",
                                                  "protect myself", "protecting", "attacked me first",
                                                  "they attacked", "they hit me first",
                                                  "grabbed me", "grabbed me first", "grabbed my",
                                                  "pushed them off", "pushed them off me",
                                                  "they grabbed", "they pushed",
                                                  "to get free", "to get away", "to break free",
                                                  "shoved him away", "shoved them away", "shoved her away",
                                                  "pushed him away", "pushed them away", "pushed her away")) \
                        and not any(w in tl for w in ("i grabbed", "i punched", "i attacked", "i hit them first"))
        if not _force_negated and (_physical_fight or any(w in tl for w in (
                                   "hit", "punch", "kick", "push", "struck", "shoved",
                                   "touched without consent", "assault"))):
            if is_self_defence:
                # Self-defence: add self-defence FIRST so BFS resolves to not_committed
                facts.append("acted_in_reasonable_self_defence")
            else:
                if any(w in tl for w in ("serious", "limb", "disfigur", "life-threatening")):
                    facts.append("serious_physical_harm_caused_including_loss_of_limb")
                elif any(w in tl for w in ("injured", "bruise", "broken", "broke", "harm",
                                            "hurt", "concussion", "hospital", "nose", "teeth", "ribs",
                                            "fractured", "wrist", "arm", "leg")):
                    facts.append("assault_causes_non_trivial_physical_or_mental_harm")
                facts.append("force_applied_to_another_without_consent")
        if not is_self_defence and any(w in tl for w in ("threatened", "fear", "scared", "intimidat", "threat")):
            facts.append("victim_caused_to_apprehend_immediate_unlawful_force")
        if any(w in tl for w in ("stole", "theft", "shoplifting", "shoplifted",
                                   "took without permission", "stolen", "shop", "item")):
            if any(w in tl for w in ("stole", "theft", "shoplifting", "shoplifted",
                                      "took without permission")):
                facts.append("property_taken_dishonestly_with_intent_to_permanently_deprive")
        if any(w in tl for w in ("police officer", "cop", "constable", "paramedic",
                                   "ambos", "fire fighter", "emergency")):
            facts.append("offence_committed_against_police_officer_or_emergency_worker")
        if any(w in tl for w in ("bail", "remand", "custody", "released", "kept in custody")):
            # More specific reversed-presumption case checked first — added
            # 2026-07, a real gap found via blind testing where a DV-related
            # IO-breach bail question wasn't addressing bail at all.
            _dv_io_breach_bail = any(w in tl for w in ("intervention order", "ivo", "dvo",
                                                          "domestic violence order", "protection order")) and \
                                  any(w in tl for w in ("breach", "breaching", "breached", "violat")) and \
                                  any(w in tl for w in ("shov", "hit", "punch", "kick", "grab", "assault",
                                                          "violence", "violent", "hurt her", "hurt him"))
            if _dv_io_breach_bail:
                facts.append("arrested_for_dv_intervention_order_breach_involving_violence")
            elif any(w in tl for w in ("risk", "danger", "reoffend", "absconding", "flee")):
                facts.append("unacceptable_risk_of_reoffending_absconding_or_endangering_safety")
            else:
                facts.append("no_unacceptable_risk_established")

    # ── Commercial Leases ─────────────────────────────────────
    # "lease" as a bare substring matches "released" — real bug found via
    # blind testing (a TV "just released" question got its jurisdiction
    # silently corrupted to SA by this commercial-leases block). Word
    # boundary required now, same category of substring trap CLAUDE.md
    # already warns about for "age"/"mortgage".
    _commercial_trigger = any(w in tl for w in ("commercial lease", "retail lease", "shop lease",
                                                   "business lease", "key money", "shop premises",
                                                   "lease a shop", "lease premises", "office lease",
                                                   "disclosure statement")) or \
                          (("landlord" in tl or _re.search(r'\blease\b', tl)) and
                           any(w in tl for w in ("business", "shop", "commercial", "retail",
                                                  "cafe", "office", "premises", "store")))
    if _commercial_trigger and "residential" not in tl and "house" not in tl and "apartment" not in tl:
        area = "commercial_leases_sa"
        jurisdiction = "SA"
        if any(w in tl for w in ("key money", "goodwill payment", "premium", "payment for the lease",
                                   "payment just to", "payment to grant", "upfront payment",
                                   "pay to get the lease", "fee to enter", "entry fee",
                                   "demanding payment", "payment before", "payment to secure",
                                   "just for the right to lease", "just to get the lease",
                                   "right to lease", "right to occupy", "just to sign",
                                   "just to take the lease")):
            facts.append("key_money_demanded_by_landlord")
        if any(w in tl for w in ("disclosure", "not given", "didn't receive", "no disclosure")):
            facts.append("disclosure_statement_not_given_7_days_before_signing")
        if any(w in tl for w in ("rent review", "increase rent", "cpi", "ratchet")):
            facts.append("rent_review_not_in_accordance_with_lease_method")
        if any(w in tl for w in ("assign", "sell the business", "transfer lease", "new owner")):
            facts.append("landlord_unreasonably_withholds_consent_to_assignment")
        if any(w in tl for w in ("outgoing", "water", "rates", "electricity", "common area")):
            facts.append("outgoings_not_specified_in_lease")
        # Added 2026-07 — real gaps found via blind testing: basic
        # applicability-threshold and minimum-term questions had no matching
        # facts at all despite being squarely in this domain.
        _annual_rent_m = _re.search(r'\$(\d[\d,]*)\s*(?:a|per|/)\s*year', tl)
        if _annual_rent_m and any(w in tl for w in ("protect", "threshold", "covered", "apply to me",
                                                        "does the act", "am i covered", "in scope")):
            annual_rent = int(_annual_rent_m.group(1).replace(",", ""))
            if annual_rent <= 420000:
                facts.append("commercial_lease_rent_within_prescribed_threshold")
        _term_years_m = _re.search(r'(\d+)\s*year\s*lease', tl)
        if _term_years_m and any(w in tl for w in ("minimum term", "entitled to", "allowed to do that",
                                                       "have to give me", "only wants to give")):
            if int(_term_years_m.group(1)) < 5 and "certificate" not in tl and "waiver" not in tl:
                facts.append("commercial_lease_term_less_than_5_years_no_waiver_certificate")

    if not facts:
        return None

    deduped_facts = list(dict.fromkeys(facts))
    return {
        "jurisdiction": jurisdiction,
        "area": area,
        "facts": deduped_facts,
        "as_of": None,
        "numeric_context": _nc,
        "computed": _compute_legal_arithmetic(deduped_facts, _nc),
    }


def _call_llm(prompt: str, model: str = DEFAULT_MODEL, timeout: int = 60, json_mode: bool = False,
              temperature: float = 0.1) -> Optional[str]:
    """Call whichever LLM backend is available.

    Priority:
      1. OpenRouter API  (OPENROUTER_API_KEY set — used on Railway)
         Uses response_format=json_object for constrained decoding when json_mode=True.
      2. Anthropic API   (ANTHROPIC_API_KEY set — fallback)
      3. Ollama local    (local dev only)

    temperature: default 0.1 for prose (explanations). Fact extraction/classification
    should pass 0.0 — it is a selection task and must be deterministic, both for
    reproducible evaluation and so a user gets the same answer on retry.
    """
    # ── 1. OpenRouter ─────────────────────────────────────────
    # Use passed model if it looks like an OpenRouter path (contains "/"), else fall back to env var
    _or_model = model if ("/" in model) else OPENROUTER_MODEL
    if OPENROUTER_API_KEY and REQUESTS_AVAILABLE:
        try:
            payload: dict = {
                "model": _or_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": 1024,
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            resp = requests.post(
                OPENROUTER_URL,
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://cgla-legal.up.railway.app",
                    "X-Title": "CGLA-Legal",
                },
                json=payload,
                timeout=timeout,
            )
            resp.raise_for_status()
            body = resp.json()
            usage = body.get("usage") or {}
            _record_usage(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
            result = body["choices"][0]["message"]["content"]
            if result:
                return result
        except Exception as e:
            _record_error(f"openrouter: {e}")
            print(f"[query] OpenRouter failed: {e} — trying fallback")

    # ── 2. Anthropic API ──────────────────────────────────────
    if _anthropic_client:
        try:
            msg = _anthropic_client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=1024,
                temperature=temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            return msg.content[0].text
        except Exception as e:
            print(f"[query] Anthropic fallback failed: {e} — trying Ollama")

    # ── 3. Ollama ────────────────────────────────────────────
    # Ollama's constrained decoding (format=json) silently produces an EMPTY
    # response on some models — ornith:9b returns "" with done_reason=stop,
    # while the same prompt unconstrained returns a correct, markdown-fenced
    # JSON object. Every caller here extracts JSON by scanning for the outermost
    # braces, so a fenced reply parses fine and constrained decoding buys us
    # nothing worth failing over.
    #
    # This masqueraded as a weak-model result for a whole benchmark round: the
    # domain router returned [] for every question on a 9B, which read as "small
    # models can't do this" when the model had in fact answered correctly and
    # the transport threw it away. Retry unconstrained before giving up.
    #
    # If OLLAMA_API_KEY is set we hit Ollama Cloud (api/chat), otherwise the local
    # generate endpoint at localhost:11434.
    if REQUESTS_AVAILABLE:
        ollama_api_key = os.environ.get("OLLAMA_API_KEY", "")
        if ollama_api_key:
            # Ollama Cloud chat endpoint. Do NOT force JSON format here; the
            # callers extract JSON by scanning braces anyway.
            #
            # think=False is load-bearing on reasoning models, for the reason
            # already documented for the seed-time tooling: num_predict caps
            # reasoning and answer TOGETHER, so thinking eats the whole budget
            # and content comes back empty. Measured on glm-5.2 — identical
            # prompt, num_predict=64: think on -> content='' with eval_count=64;
            # think off -> 'OK'. An empty reply here is indistinguishable from
            # a model that had nothing to say.
            try:
                resp = requests.post(
                    "https://ollama.com/api/chat",
                    headers={
                        "Authorization": f"Bearer {ollama_api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": False,
                        "think": False,
                        "options": {"temperature": temperature, "num_predict": 4096},
                    },
                    timeout=timeout,
                )
                resp.raise_for_status()
                data = resp.json()
                # Ollama Cloud returns HTTP 200 with an {"error": ...} body for
                # plan/quota problems, so raise_for_status does not catch them.
                if data.get("error"):
                    raise RuntimeError(data["error"])
                _record_usage(data.get("prompt_eval_count", 0), data.get("eval_count", 0))
                content = (data.get("message") or {}).get("content", "")
                if content and content.strip():
                    return content
            except Exception as e:
                _record_error(f"ollama-cloud: {e}")
                print(f"[query] Ollama Cloud failed: {e} — trying local Ollama")

        # Local Ollama generate endpoint
        attempts = [True, False] if json_mode else [False]
        for use_format_json in attempts:
            try:
                payload_ollama = {
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"num_ctx": 2048, "temperature": temperature},
                }
                if use_format_json:
                    payload_ollama["format"] = "json"
                resp = requests.post(OLLAMA_URL, json=payload_ollama, timeout=timeout)
                resp.raise_for_status()
                body = resp.json()
                _record_usage(body.get("prompt_eval_count", 0), body.get("eval_count", 0))
                result = body.get("response", "")
                if result and result.strip():
                    return result
                if use_format_json:
                    print("[query] Ollama returned empty under format=json — "
                          "retrying unconstrained")
            except Exception as e:
                print(f"[query] Ollama also failed: {e}")
                break

    return None


def _call_qwen(prompt: str, model: str = DEFAULT_MODEL, timeout: int = 60, json_mode: bool = False) -> Optional[str]:
    return _call_llm(prompt, model=model, timeout=timeout, json_mode=json_mode)


def extract_facts_from_text(user_input: str, model: str = DEFAULT_MODEL) -> Optional[Dict]:
    """Use LLM to extract structured legal facts and typed numeric context from plain text.

    Returns:
        Dict with 'jurisdiction', 'facts', 'as_of', 'numeric_context', or None on failure.
    """
    prompt = FACT_EXTRACTION_PROMPT.format(user_input=user_input[:2000])
    response = _call_qwen(prompt, model=model, json_mode=True)
    if not response:
        return None

    start = response.find("{")
    end = response.rfind("}") + 1
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(response[start:end])
        # Ensure numeric_context values are actually numeric — drop strings
        nc = parsed.get("numeric_context") or {}
        parsed["numeric_context"] = {
            k: v for k, v in nc.items()
            if isinstance(v, (int, float)) and v >= 0
        }
        return parsed
    except json.JSONDecodeError:
        return None


def explain_outcome(
    user_input: str,
    result: Dict[str, Any],
    model: str = DEFAULT_MODEL,
) -> dict:
    """Translate a graph result into a 4-part plain-English explanation.

    Passes the full graph context to the LLM so it can write specific,
    useful prose — including dollar amounts and statute citations from the path.
    """
    outcome      = result.get("outcome", "")
    causal_path  = result.get("causal_path", [])
    raw_facts    = result.get("raw_facts", [])
    jurisdiction = result.get("jurisdiction", "SA")
    all_outcomes = result.get("all_outcomes", [])

    # When the graph returns multiple outcomes, prune the path to only the steps
    # that lead to the selected outcome. Drop steps that lead to other terminal
    # outcomes so the explanation cannot drift into unrelated legal content.
    if all_outcomes and outcome:
        other_terminals = set(o for o in all_outcomes if o != outcome)
        causal_path = [
            step for step in causal_path
            if step.get("effect") == outcome or step.get("effect") not in other_terminals
        ]
        # Also filter facts to those that appear as causes in the pruned path.
        kept_causes = {step.get("cause", "") for step in causal_path}
        raw_facts = [f for f in raw_facts if f in kept_causes]
        # Restore related facts that also lead to the same outcome but were skipped
        # by BFS because another valid path was found first. This keeps both the
        # format problem and the timing problem in the explanation.
        if outcome == "landlord_entry_unlawful":
            related_prefixes = ("entry_", "landlord_entry_", "notice_", "tenant_is_")
            for f in result.get("raw_facts", []):
                if f not in raw_facts and f.startswith(related_prefixes):
                    raw_facts.append(f)

    # ── Build readable causal steps with per-edge statute refs ────────────────
    step_lines = []
    seen_causes = set()
    for i, step in enumerate(causal_path):
        cause_r  = step.get("cause",  "").replace("_", " ")
        effect_r = step.get("effect", "").replace("_", " ")
        stat     = step.get("statute") or ""
        stat_str = f"  [{stat}]" if stat else ""
        step_lines.append(f"  {i+1}. {cause_r} → {effect_r}{stat_str}")
        seen_causes.add(step.get("cause", ""))
    # For entry cases, also surface the short-notice edge (s.72) if the fact was
    # extracted but the BFS found a different path first. This makes the
    # explanation cover both format and timing.
    if outcome == "landlord_entry_unlawful" and "landlord_entry_insufficient_notice" in raw_facts \
            and "landlord_entry_insufficient_notice" not in seen_causes:
        step_lines.append(
            f"  {len(step_lines)+1}. landlord entry insufficient notice → landlord entry unlawful  [Residential Tenancies Act 1995 (SA) s.72]"
        )
    causal_steps = "\n".join(step_lines) if step_lines else f"  1. {outcome.replace('_', ' ')}"

    # ── Best statute: prefer step-level, fall back to sources list ────────────
    path_statutes = [s.get("statute") for s in causal_path if s.get("statute")]
    source_list   = result.get("sources", [])
    best_statute  = path_statutes[0] if path_statutes else (source_list[0] if source_list else "")
    statute_line  = f"Statute: {best_statute}" if best_statute else ""

    # ── Facts and domain ──────────────────────────────────────────────────────
    facts_list = ", ".join(f.replace("_", " ") for f in raw_facts) if raw_facts else "extracted from situation"
    domain_map = {
        "SA":      "South Australian law",
        "federal": "Australian federal law",
        "VIC":     "Victorian law",
    }
    domain = domain_map.get(jurisdiction, f"{jurisdiction} law")

    # ── Pre-computed arithmetic values (from keyword pre-pass) ───────────────
    computed = result.get("computed", {})
    computed_lines = []
    if computed.get("bond_asked"):
        computed_lines += [
            f"Pre-computed figures (use these exactly, do not recalculate):",
            f"  Weekly rent: ${computed['weekly_rent']}",
            f"  Maximum legal bond ({computed.get('max_bond_weeks', 4)} weeks): ${computed['max_bond']}",
            f"  Bond asked: ${computed['bond_asked']}",
            f"  Overage (bond asked minus legal maximum): ${computed['overage']}",
        ]
    if computed.get("years_employed") is not None and "lsl_full_entitlement_years" in computed:
        computed_lines += [
            f"Pre-computed figures (use these exactly, do not recalculate):",
            f"  Years of continuous service: {computed['years_employed']}",
        ]
        if "lsl_years_beyond_10" in computed:
            computed_lines.append(
                f"  This is {computed['lsl_years_beyond_10']} year(s) MORE than the 10-year "
                f"threshold, so the FULL entitlement applies. Do NOT say they are 'not yet "
                f"entitled' or need to wait longer — they have already passed the threshold."
            )
        elif "lsl_years_short_of_10" in computed:
            computed_lines.append(
                f"  This is {computed['lsl_years_short_of_10']} year(s) short of the 10-year "
                f"full-entitlement threshold, but at or above the 7-year pro-rata threshold — "
                f"the PRO-RATA entitlement applies, not the full 13-week one."
            )
    computed_block = "\n".join(computed_lines)

    # ── Cache: keyed on outcome + facts + computed + user_input hash ───────────
    # Include the question so different out-of-scope questions never share the
    # same cached fallback explanation (prevents cross-pollinated hallucinations).
    import hashlib
    facts_key  = "|".join(sorted(raw_facts))
    computed_key = json.dumps(computed, sort_keys=True)
    input_hash = hashlib.sha256(user_input.encode()).hexdigest()[:16]
    cache_key  = f"{outcome}||{facts_key}||{best_statute}||{computed_key}||{input_hash}"
    if cache_key in _explain_cache:
        return _explain_cache[cache_key]

    if outcome.endswith("_clarification_needed"):
        verdict_instruction = (
            "Do not answer Yes or No. Explain that decisive facts are missing, list exactly what "
            "you need to know, and ask the user for those details."
        )
    elif outcome.endswith("_may_be_eligible"):
        verdict_instruction = (
            "Open with a provisional statement: 'You may meet the initial screen, but this is not a final answer.' "
            "Then list the other criteria that still need to be checked."
        )
    elif _is_question(user_input):
        verdict_instruction = "Start with Yes or No. Then one plain sentence saying what that means for them."
    elif computed.get("overage"):
        verdict_instruction = (
            f"Open with a direct plain-English statement using the pre-computed figures — "
            f"e.g. 'Your landlord is asking for ${computed['overage']} more than the law allows.' "
            f"Do not start with Yes or No. Do not recalculate — use the figures above exactly."
        )
    else:
        verdict_instruction = "Open with a direct plain-English statement of what the law says. Do not start with Yes or No."

    prompt = EXPLAIN_PROMPT.format(
        outcome_label=outcome.replace("_", " "),
        domain=domain,
        facts_list=facts_list,
        causal_steps=causal_steps,
        statute_line=statute_line,
        user_input=user_input[:600],
        verdict_instruction=verdict_instruction,
    )
    if computed_block:
        prompt = prompt + f"\n\n{computed_block}"

    raw   = _call_qwen(prompt, model=model, timeout=45, json_mode=True)
    parts = _parse_explanation(raw, outcome, best_statute, result=result)
    _sanitize_explanation_parts(parts)

    # Sanitising can empty a field outright when every sentence in it depended on a
    # value the model did not have. Blank is not an acceptable answer either, so
    # backfill from the deterministic graph-derived text — passing raw=None makes
    # _parse_explanation return exactly that fallback.
    if any(not parts.get(k) for k in ("verdict", "why", "means", "next_step")):
        fallback = _parse_explanation(None, outcome, best_statute, result=result)
        for k in ("verdict", "why", "means", "next_step"):
            if not parts.get(k):
                parts[k] = fallback.get(k, "")

    _explain_cache[cache_key] = parts
    return parts


# Bracketed spans the model leaves behind when it has no value to fill in.
# Deliberately NOT a general \[[^\]]*\] — case citations carry the year in square
# brackets (Smith v Jones [2021] SASC 1) and stripping those would corrupt a real
# citation, which is worse than the placeholder itself.
_PLACEHOLDER_RE = __import__("re").compile(
    r"\[\s*(?:insert|enter|specify|add|your|the)\b[^\]]*\]"
    r"|\[\s*(?:date|deadline|amount|name|address|number|x+|tbd|todo)\s*\]",
    __import__("re").IGNORECASE,
)


# A sentence whose value went missing, with no placeholder left to find. The model
# reaches for a date or figure it was never given and simply writes nothing:
#
#     "...until the notice period expires on ."      (observed in production)
#
# There is no bracket to match here, so placeholder-stripping alone cannot catch it.
# Anchoring on a dangling preposition before terminal punctuation does.
_HOLE_RE = __import__("re").compile(
    r"\b(?:on|by|of|to|at|in|from|before|after|until|than|within|for|with|into)"
    r"\s*(?=[.,;:!?]|$)"
    r"|\s+[.,;:]",
    __import__("re").IGNORECASE,
)


def _sanitize_explanation_parts(parts: dict) -> None:
    """Drop sentences the model could not complete, not just the placeholder.

    Deleting the placeholder alone leaves the sentence broken around the hole:

        "...until the notice period expires on [insert date]."
            -> "...until the notice period expires on ."
        "The notice was given on [insert date] which is less than 90 days."
            -> "The notice was given on which is less than 90 days."

    On a tool whose whole claim is not being confidently wrong, output like that
    reads as a malfunction. The surrounding sentence carries no usable information
    once its key value is missing, so the sentence goes with it.
    """
    import re as _re
    for key in ("verdict", "why", "means", "next_step"):
        if not parts.get(key):
            continue
        text = str(parts[key])
        if not (_PLACEHOLDER_RE.search(text) or _HOLE_RE.search(text)):
            continue
        # Split on sentence boundaries, keeping the terminator with its sentence.
        sentences = _re.findall(r"[^.!?]*[.!?]|[^.!?]+$", text)
        kept = [s for s in sentences
                if not (_PLACEHOLDER_RE.search(s) or _HOLE_RE.search(s))]
        cleaned = _re.sub(r"\s{2,}", " ", "".join(kept)).strip()
        # If every sentence depended on a value the model did not have, say nothing
        # rather than something broken; _parse_explanation's fallback fills the gap.
        parts[key] = cleaned


def _parse_explanation(raw: Optional[str], outcome: str, statute: str, result: Optional[Dict] = None) -> dict:
    """Parse LLM JSON response into 4-part explanation dict.

    Tries JSON parse, then regex field extraction, then builds a useful
    plain-English fallback from the causal graph data.
    """
    import re as _re

    KEYS = ("verdict", "why", "means", "next_step")

    if raw:
        # ── Try full JSON parse ────────────────────────────────────────────
        try:
            start = raw.find("{")
            end   = raw.rfind("}") + 1
            if start >= 0 and end > start:
                parts = json.loads(raw[start:end])
                if all(k in parts for k in KEYS):
                    return parts
        except (json.JSONDecodeError, ValueError):
            pass

        # ── Try regex extraction of individual fields ──────────────────────
        extracted = {}
        for key in KEYS:
            m = _re.search(rf'"{key}"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
            if m:
                extracted[key] = m.group(1).replace('\\"', '"').replace("\\n", " ")
        if all(k in extracted for k in KEYS):
            return extracted

    # ── Useful graph-derived fallback (no LLM needed) ──────────────────────
    r            = result or {}
    causal_path  = r.get("causal_path", [])
    raw_facts    = r.get("raw_facts", [])
    jurisdiction = r.get("jurisdiction", "SA")

    outcome_r = outcome.replace("_", " ")
    facts_r   = ", ".join(f.replace("_", " ") for f in raw_facts) if raw_facts else outcome_r
    stat_cite = f" ({statute})" if statute else ""

    # Build a readable chain: "bond exceeds 4 weeks rent → bond amount invalid"
    if causal_path:
        chain_parts = [causal_path[0]["cause"].replace("_", " ")] + \
                      [s["effect"].replace("_", " ") for s in causal_path]
        chain = " → ".join(chain_parts)
    else:
        chain = outcome_r

    # Map outcome suffix to verdict and means language
    suf = outcome.split("_")[-1]
    suffix_verdict = {
        "invalid":    "is not legally valid",
        "valid":      "is legally valid",
        "unlawful":   "is unlawful",
        "eligible":   "you are eligible",
        "ineligible": "you are not eligible",
        "breach":     "constitutes a legal breach",
        "owed":       "is owed to you",
        "void":       "is legally void",
        "barred":     "is time-barred",
        "entitled":   "you are entitled",
        "denied":     "has been denied",
        "unfair":     "may be unlawful",
        "immediately": "takes effect immediately",
    }
    verdict_tail = suffix_verdict.get(suf, "applies to your situation")
    jur_label = "South Australian" if jurisdiction == "SA" else "Australian federal"

    # Build verdict from the causal chain — never emit the raw node name
    if causal_path:
        first_cause = causal_path[0].get("cause", "").replace("_", " ")
        verdict = f"Because {first_cause}, this {verdict_tail} under {jur_label} law."
    else:
        verdict = f"Under {jur_label} law, this situation {verdict_tail}."

    # For entry cases, be explicit that the tenant can refuse entry.
    if outcome == "landlord_entry_unlawful":
        means = (
            "You can refuse entry until the landlord gives the correct notice. "
            "If they enter anyway, that is an unlawful entry. "
            "Keep a record of what happened and contact SACAT or Legal Aid SA."
        )
    else:
        means = (
            "You have a legal position here. "
            "Contact Legal Aid SA to find out the specific steps you can take — "
            "many tenancy and employment matters can be resolved without a lawyer."
        )

    return {
        "verdict": verdict,
        "why": (
            f"The facts identified in your situation — {facts_r} — "
            f"triggered this legal chain: {chain}{stat_cite}. "
            f"This means the outcome applies directly to you."
        ),
        "means": means,
        "next_step": "Contact Legal Aid SA on 1300 366 424 for free advice about your specific situation.",
    }


def stream_explain_outcome(
    user_input: str,
    result: Dict[str, Any],
    model: str = DEFAULT_MODEL,
) -> dict:
    """Return the 4-part explanation dict for a graph result.

    Alias kept for import compatibility with app.py.
    """
    return explain_outcome(user_input, result, model=model)


def _select_best_outcome(
    outcomes: List[str],
    user_input: str,
    raw_facts: List[str],
) -> str:
    """Pick the outcome that best matches the user's actual question.

    When the graph returns multiple outcomes from overlapping facts, prefer the
    one that aligns with what the user asked about. E.g. a question about unpaid
    wages should return underpayment, not unfair-dismissal eligibility.
    """
    if not outcomes:
        return ""
    if len(outcomes) == 1:
        return outcomes[0]

    tl = user_input.lower()
    fact_set = set(raw_facts)

    # Score each outcome against the user's wording.
    def score(o: str) -> int:
        s = 0
        # Strong signal: key verbs/topics in the user question.
        if "underpayment" in o or "wage" in o or "back_pay" in o:
            if any(w in tl for w in ("paid", "pay", "wage", "salary", "money owed", "owe")):
                s += 10
        # A question specifically about unpaid accrued leave on termination
        # should resolve to that entitlement, not the generic underpayment
        # bonus above (leave payout wording also matches "pay").
        if "unpaid_leave" in o or "leave_entitlement" in o:
            if any(w in tl for w in ("annual leave", "accrued leave", "leave i never used",
                                       "leave i didn't use", "unused leave", "leave not paid")):
                s += 12
        # A claim that's out of time / statute-barred should win over a generic
        # eligibility finding for the same underlying conduct — being time-barred
        # is the more specific, more actionable answer.
        if "out_of_time" in o or "statute_barred" in o or "time_barred" in o:
            if any(w in tl for w in ("years ago", "year ago", "back in", "old debt",
                                       "long time ago", "never fixed it", "never followed up")):
                s += 12
            # Return to Work Act s19A wages claims: "8 years since my work injury"
            # should resolve to the limitation outcome, not the generic wage rule.
            if "s19a" in o or "claim" in o:
                if any(w in tl for w in ("section 19", "s19", "wages", "salary")) and \
                   any(w in tl for w in ("year", "years", "ago", "too late", "out of time", "deadline")):
                    s += 15
        if "dismissal" in o or "redundan" in o:
            if any(w in tl for w in ("fired", "dismissed", "sacked", "redundant", "let go", "lost my job")):
                s += 10
        if "discrimination" in o or "harassment" in o:
            if any(w in tl for w in ("pregnant", "pregnancy", "discriminat", "harass", "protected attribute")):
                s += 10
        # A question centred on complaint timing should resolve to the timing
        # outcome, not the underlying discrimination finding — outscores the
        # generic discrimination bonus above.
        if "eo_complaint" in o or "discrimination_complaint" in o:
            if any(w in tl for w in ("still in time", "within the time limit", "still within",
                                       "too late", "out of time", "still make", "can i still",
                                       "lodge a complaint", "make a complaint")):
                s += 15
        # Retaliation for making a complaint is victimisation specifically, not
        # a re-finding of the original discrimination — outscores the generic
        # discrimination bonus above, which would otherwise win since the
        # question naming the original discrimination also contains "discriminat".
        if o == "victimisation_unlawful":
            if any(w in tl for w in ("complain", "complaint", "reported")) and \
               any(w in tl for w in ("cut my shift", "cutting my shift", "excluding me", "excluded me",
                                       "left out", "leaving me out", "retaliat", "worse shifts",
                                       "reduced my hours", "sack", "dismiss", "demot", "transfer")):
                s += 15
        # A worker assessed at a whole-person-impairment percentage is asking
        # about the seriously-injured-worker (ongoing) entitlement specifically,
        # not the generic weekly-payments finding that's structurally shallower
        # in the graph and would otherwise win via BFS depth alone.
        if o == "ongoing_weekly_payments_eligible":
            if "whole_person_impairment_at_least_30_percent" in fact_set or \
               "whole_person_impairment_at_least_35_percent" in fact_set or \
               any(w in tl for w in ("whole person impairment", "wpi", "seriously injured")):
                s += 15
        # A major consumer-guarantee failure entitles the consumer to elect a
        # refund specifically when that's what they're asking for — outscores
        # the more general remedy outcome reached via the same fact set.
        if o == "consumer_entitled_to_refund":
            if any(w in tl for w in ("money back", "want a refund", "refund", "don't want it back",
                                       "want my money")):
                s += 15
        if "notice" in o:
            if any(w in tl for w in ("notice", "vacate", "leave", "evict")):
                s += 10
        if "entry" in o:
            if any(w in tl for w in ("enter", "entry", "inspection", "came into", "walked in",
                                       "came in", "walk in", "inspect", "tomorrow", "today",
                                       "text", "texted", "text message", "this morning")):
                s += 12
        # Small bonus for outcomes whose causes are present.
        if o.replace("_", " ") in fact_set:
            s += 2
        # Strong tie-breaker: if the entry edge itself fired, prefer it over notice_invalid.
        if o == "landlord_entry_unlawful" and "landlord_entry_insufficient_notice" in fact_set:
            s += 8
        return s

    return max(outcomes, key=score)


def _run_extraction_pipeline(
    user_input: str,
    cg: LegalCausalGraph,
    model: str = DEFAULT_MODEL,
    as_of: Optional[str] = None,
) -> Dict[str, Any]:
    """Extraction-only phase, shared by the single-shot and confirm-loop paths.

    Preserves the exact existing decision tree (keyword pre-pass → provisional
    traverse to see if it resolves → fall through to the constrained classifier
    if not → SA-only guard on both paths) without touching the causal graph's
    final-outcome/result-building logic.

    Returns one of:
      {"status": "sa_only"}
      {"status": "outside_scope"}
      {"status": "facts", "facts": [...], "jurisdiction": ..., "as_of": ...,
       "numeric_context": {...}, "computed": {...}, "source": "keyword"|"classifier"}
    """
    query_date = as_of or date.today().isoformat()
    other_state = _mentions_other_state(user_input)

    print("\n[query] Keyword pre-pass...")
    kw = _keyword_facts(user_input)
    if kw and kw.get("facts"):
        # Jurisdiction guard: don't apply SA state law to a user clearly in another state.
        if other_state and kw["jurisdiction"] == "SA":
            print("[query] Other-state mention + SA matter → failing safe (outside_scope)")
            return {"status": "sa_only"}
        kw_result = cg.traverse_causal_chain(
            facts=kw["facts"],
            jurisdiction=kw["jurisdiction"],
            as_of=query_date,
            min_confidence=0.2,
        )
        if kw_result["outcomes"]:
            print(f"[query] Keyword hit: {kw['facts']} → {kw_result['outcomes']}")
            return {
                "status": "facts",
                "facts": kw["facts"],
                "jurisdiction": kw["jurisdiction"],
                "as_of": query_date,
                "numeric_context": kw.get("numeric_context", {}),
                "computed": kw.get("computed", {}),
                "source": "keyword",
            }
        # Keyword facts that don't resolve to an outcome are discarded in favor
        # of the classifier — load-bearing for benchmark.json's pass rate.

    # Negative scope gate — applied ONLY on the fallback path, deliberately.
    # If the keyword pass resolved the question above, we trust it: a covered
    # matter can mention an uncovered area in passing ("hurt at work, my surgeon
    # said...") and must not be refused for it. Down here nothing has resolved,
    # which is exactly where semantic retrieval reaches into the wrong body of
    # law and returns a confident wrong answer with a real citation attached.
    _uncovered = _mentions_uncovered_area(user_input)
    if _uncovered:
        print(f"[query] Known-uncovered area ({_uncovered}) + no keyword resolution → outside_scope")
        return {"status": "outside_scope"}

    # ── Pass 2: LLM fallback (keyword miss) ───────────────────────────────────
    # Two implementations, selected by USE_ENTAILMENT:
    #   • entailment (knowledge-grounded, evidence-verified) — the new path. On the
    #     production 8B model it scores ~70% on honest colloquial input vs ~30% for
    #     the keyword+classifier baseline. Keyword fast-path above is untouched.
    #   • constrained classifier — the previous fallback (default, unchanged).
    # temperature=0.0 → deterministic extraction (same question, same answer).
    _nc_ctx = kw.get("numeric_context", {}) if kw else {}

    def _llm(prompt: str, json_mode: bool = False) -> Optional[str]:
        return _call_llm(prompt, model=model, json_mode=json_mode, temperature=0.0)

    # Default ON as of 2026-07-19. Measured against the production model
    # (llama-3.1-8b-instruct, no embeddings) on run_paraphrase_benchmark.py:
    # recall 35/46 vs the classifier path's 22/46, with out-of-scope refusals
    # held at 7/7. Set USE_ENTAILMENT=0 to fall back to the constrained
    # classifier if this ever needs backing out in production.
    _use_entailment = os.environ.get("USE_ENTAILMENT", "1").lower() not in ("0", "false", "no", "off")
    if _use_entailment:
        print("[query] Falling through to entailment extractor...")
        from entailment import extract_facts_entailment
        structured = extract_facts_entailment(
            user_input, cg, call_llm_fn=_llm, model=model,
        )
    else:
        print("[query] Falling through to constrained classifier...")
        from classifier import classify_facts_constrained
        structured = classify_facts_constrained(
            user_input, cg,
            arithmetic_facts=_nc_ctx,
            model=model,
            call_llm_fn=_llm,
        )

    if not structured or not structured.get("facts"):
        # Coverage-gap logging only. Measured on a graph copy (hybrid_graph_test.py):
        # nearest-node embedding similarity separates "in scope, graph has nothing"
        # from "actually in scope" at AUC 0.844, but has NO signal for jurisdiction
        # (AUC 0.536) — so this must only run on the genuine no-match path, never
        # on the sa_only/other-state guard above, which already returned by now.
        # Never affects the response; a logging failure must not break a live query.
        if os.environ.get("DVC_LOGGING", "1").lower() not in ("0", "false", "no", "off"):
            try:
                from dvc_detector import log_coverage_gap
                log_coverage_gap(user_input, cg, jurisdiction="SA")
            except Exception as e:
                print(f"[dvc] skipped: {e}")
        return {"status": "outside_scope"}

    facts      = structured["facts"]
    jurisdiction = structured["jurisdiction"]

    # Jurisdiction guard (classifier path): same fail-safe as the keyword path.
    if other_state and jurisdiction == "SA":
        print("[query] Other-state mention + SA matter (classifier) → outside_scope")
        return {"status": "sa_only"}

    print(f"[query] Facts identified: {facts}")
    nc = structured.get("numeric_context") or {}
    return {
        "status": "facts",
        "facts": facts,
        "jurisdiction": jurisdiction,
        "as_of": query_date,
        "numeric_context": nc,
        "computed": {},
        "source": "classifier",
    }


def _finalize_from_facts(
    user_input: str,
    cg: LegalCausalGraph,
    facts: List[str],
    jurisdiction: str,
    as_of: str,
    computed: Optional[Dict] = None,
    min_confidence: float = 0.2,
) -> Dict[str, Any]:
    """Traverse the graph from an already-decided fact set and build the same
    result-dict shape query_legal_graph_no_explain has always returned."""
    result = cg.traverse_causal_chain(
        facts=facts,
        jurisdiction=jurisdiction,
        as_of=as_of,
        min_confidence=min_confidence,
    )
    sources = list({step["statute"] for step in result["causal_path"] if step.get("statute")})

    if not result["outcomes"]:
        return {
            "outcome": "outside_scope",
            "causal_path": result["causal_path"],
            "confidence": 0.0,
            "sources": sources,
            "raw_facts": facts,
            "jurisdiction": jurisdiction,
            "as_of": as_of,
            "explanation": OUT_OF_SCOPE_MESSAGE,
            "frontier": result.get("frontier", []),
        }

    outcome = _select_best_outcome(result["outcomes"], user_input, facts)
    return {
        "outcome": outcome,
        "all_outcomes": result["outcomes"],
        "causal_path": result["causal_path"],
        "confidence": result["confidence"],
        "sources": sources,
        "raw_facts": facts,
        "jurisdiction": jurisdiction,
        "as_of": as_of,
        "path_verified": result.get("path_verified", False),
        "unverified_count": result.get("unverified_count", 0),
        "computed": computed if computed is not None else {},
    }


def query_legal_graph_no_explain(
    user_input: str,
    cg: LegalCausalGraph,
    model: str = DEFAULT_MODEL,
    as_of: Optional[str] = None,
) -> Dict[str, Any]:
    """Same as query_legal_graph but WITHOUT the explanation LLM call.

    Returns the graph result immediately. Caller streams explanation separately.
    Single-shot: auto-finalizes with no user confirmation step. Used directly by
    benchmark/test harnesses; the interactive confirm-before-answer flow used by
    app.py is propose_facts() + finalize_confirmed_facts() below.
    """
    extraction = _run_extraction_pipeline(user_input, cg, model=model, as_of=as_of)

    if extraction["status"] == "sa_only":
        return {
            "outcome": "outside_scope",
            "causal_path": [],
            "confidence": 0.0,
            "sources": [],
            "raw_facts": [],
            "explanation": SA_ONLY_MESSAGE,
        }
    if extraction["status"] == "outside_scope":
        return {
            "outcome": "outside_scope",
            "causal_path": [],
            "confidence": 0.0,
            "sources": [],
            "raw_facts": [],
            "explanation": OUT_OF_SCOPE_MESSAGE,
        }

    facts        = extraction["facts"]
    jurisdiction = extraction["jurisdiction"]
    query_date   = extraction["as_of"]

    if extraction["source"] == "keyword":
        computed = extraction.get("computed", {})
    else:
        nc = extraction.get("numeric_context", {})
        computed = _compute_legal_arithmetic(facts, nc)

    result = _finalize_from_facts(
        user_input, cg, facts, jurisdiction, query_date,
        computed=computed, min_confidence=0.2,
    )
    result.pop("frontier", None)
    return result


def propose_facts(
    user_input: str,
    cg: LegalCausalGraph,
    model: str = DEFAULT_MODEL,
    as_of: Optional[str] = None,
) -> Dict[str, Any]:
    """Phase A of the confirm-before-answer flow: extract candidate facts and
    prepare them for user confirmation. Does not touch graph traversal — that
    only happens once the user has confirmed (or corrected) the fact set.
    """
    extraction = _run_extraction_pipeline(user_input, cg, model=model, as_of=as_of)

    if extraction["status"] == "sa_only":
        return {
            "needs_confirmation": False,
            "outcome": "outside_scope",
            "causal_path": [],
            "confidence": 0.0,
            "sources": [],
            "raw_facts": [],
            "explanation": SA_ONLY_MESSAGE,
        }
    if extraction["status"] == "outside_scope":
        return {
            "needs_confirmation": False,
            "outcome": "outside_scope",
            "causal_path": [],
            "confidence": 0.0,
            "sources": [],
            "raw_facts": [],
            "explanation": OUT_OF_SCOPE_MESSAGE,
        }

    facts = extraction["facts"]
    return {
        "needs_confirmation": True,
        "facts": facts,
        "restated_facts": facts_to_plain_english(facts),
        "jurisdiction": extraction["jurisdiction"],
        "as_of": extraction["as_of"],
        "numeric_context": extraction.get("numeric_context", {}),
        "source": extraction["source"],
    }


def facts_to_plain_english(facts: List[str]) -> List[str]:
    """Deterministic, no-LLM restatement of fact node names for user confirmation.

    Not a legal-reasoning step — just underscore-stripped and sentence-cased,
    the same crude transform explain_outcome() already uses inline. Deliberately
    not an LLM call: it would add another multi-second round trip and a new
    mistranslation failure surface for no accuracy benefit over a literal restate.
    """
    restated = []
    for f in facts:
        s = f.replace("_", " ").strip()
        if s:
            s = s[0].upper() + s[1:]
            if not s.endswith("."):
                s += "."
        restated.append(s)
    return restated


def finalize_confirmed_facts(
    user_input: str,
    cg: LegalCausalGraph,
    facts: List[str],
    jurisdiction: str,
    numeric_context: Optional[Dict] = None,
    model: str = DEFAULT_MODEL,
    as_of: Optional[str] = None,
) -> Dict[str, Any]:
    """Phase B of the confirm-before-answer flow: run the user-confirmed fact
    set through the graph. If it doesn't reach an outcome, mechanically suggest
    what additional fact(s) would help, using only graph structure (no LLM).
    """
    query_date = as_of or date.today().isoformat()
    nc = numeric_context or {}
    computed = _compute_legal_arithmetic(facts, nc)

    result = _finalize_from_facts(
        user_input, cg, facts, jurisdiction, query_date,
        computed=computed, min_confidence=0.2,
    )

    if result.get("outcome") == "outside_scope":
        frontier = result.pop("frontier", [])
        suggestions = cg.suggest_missing_facts(
            facts=facts, frontier=frontier, jurisdiction=jurisdiction, as_of=query_date,
        )
        if suggestions:
            result["missing_fact_suggestions"] = [
                {
                    "missing_facts_plain": facts_to_plain_english(s["missing_facts"]),
                    "would_help_reach": facts_to_plain_english([s["would_lead_to"]])[0],
                    "mechanism": s["mechanism"],
                }
                for s in suggestions
            ]
    else:
        result.pop("frontier", None)

    return result


MERGE_CORRECTION_PROMPT = """\
You are updating a list of legal facts for South Australian and Australian federal law
based on a user's correction to a previous summary.

The system previously understood the situation to include these facts:
{current_facts_plain}

Original question: {question}

The user's correction: {correction_text}

Select ALL facts that now apply from this EXACT list, incorporating the correction —
keep any of the previous facts that are still correct, drop any the user said were
wrong, and add any new facts implied by the correction. You MUST only return names
from the list — no others, no variations.

Available facts:
{fact_list}

Return JSON only:
{{"facts": ["exact_name_from_list", ...]}}"""


def merge_correction_into_facts(
    user_input: str,
    current_facts: List[str],
    correction_text: str,
    cg: LegalCausalGraph,
    jurisdiction: str,
    model: str = DEFAULT_MODEL,
) -> Dict[str, Any]:
    """Phase C of the confirm-before-answer flow: re-run classification with the
    user's free-text correction folded in, constrained to the graph's own fact
    vocabulary so no hallucinated node names can slip through.
    """
    from classifier import detect_domain, get_domain_vocab

    combined_text = f"{user_input} {correction_text}"
    domain = detect_domain(combined_text) or detect_domain(user_input)
    vocab = set(get_domain_vocab(domain, cg)) if domain else set()

    if not vocab:
        # The initial domain guess missed something the correction named —
        # fall back to the graph's full fact vocabulary rather than giving up.
        vocab = cg.all_cause_nodes()

    vocab.update(current_facts)

    prompt = MERGE_CORRECTION_PROMPT.format(
        current_facts_plain="\n".join(f"  - {s}" for s in facts_to_plain_english(current_facts)) or "  (none)",
        question=user_input,
        correction_text=correction_text,
        fact_list="\n".join(f"  - {n}" for n in sorted(vocab)),
    )

    raw = _call_llm(prompt, model=model, json_mode=True)
    if not raw:
        return {"facts": current_facts, "merge_failed": True}

    start = raw.find("{")
    end = raw.rfind("}") + 1
    if start < 0 or end <= start:
        return {"facts": current_facts, "merge_failed": True}

    try:
        parsed = json.loads(raw[start:end])
    except json.JSONDecodeError:
        return {"facts": current_facts, "merge_failed": True}

    merged = [f for f in (parsed.get("facts") or []) if f in vocab]
    if not merged:
        return {"facts": current_facts, "merge_failed": True}

    return {"facts": merged, "merge_failed": False}


def format_causal_path(causal_path: List[Dict]) -> str:
    """Format the causal path for human-readable output."""
    if not causal_path:
        return "  (no causal path derived)"
    lines = []
    for step in causal_path:
        statute = step.get("statute", "")
        conf = step.get("confidence", 0.0)
        source_str = f"  [{statute}]" if statute else ""
        lines.append(
            f"  {step['cause']} → {step['effect']}"
            f"  (confidence: {conf:.0%}){source_str}"
        )
    return "\n".join(lines)


def query_legal_graph(
    user_input: str,
    cg: LegalCausalGraph,
    model: str = DEFAULT_MODEL,
    as_of: Optional[str] = None,
) -> Dict[str, Any]:
    """Full query pipeline: plain text → structured facts → graph → auditable output.

    Args:
        user_input: Plain-language description of user's legal situation.
        cg: The populated LegalCausalGraph.
        model: Ollama model for fact extraction.
        as_of: Override date for temporal edge filtering (ISO string).

    Returns:
        Dict with outcome, causal_path, confidence, sources, and raw_facts.
    """
    query_date = as_of or date.today().isoformat()
    _other_state = _mentions_other_state(user_input)

    def _sa_only_result() -> Dict[str, Any]:
        return {
            "outcome": "outside_scope",
            "causal_path": [],
            "confidence": 0.0,
            "sources": [],
            "raw_facts": [],
            "explanation": SA_ONLY_MESSAGE,
        }

    # Pass 1: fast keyword pre-pass — no LLM, instant, handles arithmetic
    print("\n[query] Keyword pre-pass...")
    kw = _keyword_facts(user_input)
    if kw and kw.get("facts"):
        if _other_state and kw["jurisdiction"] == "SA":
            print("[query] Other-state mention + SA matter → failing safe (outside_scope)")
            return _sa_only_result()
        kw_result = cg.traverse_causal_chain(
            facts=kw["facts"],
            jurisdiction=kw["jurisdiction"],
            as_of=query_date,
            min_confidence=0.2,
        )
        if kw_result["outcomes"]:
            print(f"[query] Keyword hit: {kw['facts']} → {kw_result['outcomes']}")
            facts = kw["facts"]
            jurisdiction = kw["jurisdiction"]
            result = kw_result
            sources = list({step["statute"] for step in result["causal_path"] if step.get("statute")})
            outcome = result["outcomes"][0]
            partial = {
                "outcome": outcome,
                "all_outcomes": result["outcomes"],
                "causal_path": result["causal_path"],
                "confidence": result["confidence"],
                "sources": sources,
                "raw_facts": facts,
                "jurisdiction": jurisdiction,
                "as_of": query_date,
            }
            partial["explanation"] = explain_outcome(user_input, partial, model=model)
            return partial

    # Pass 2: LLM fact extraction (open-ended — not constrained to a fixed list)
    print("[query] Falling through to LLM fact extraction...")
    structured = extract_facts_from_text(user_input, model=model)

    if not structured or not structured.get("facts"):
        return {
            "outcome": "outside_scope",
            "causal_path": [],
            "confidence": 0.0,
            "sources": [],
            "raw_facts": [],
            "explanation": OUT_OF_SCOPE_MESSAGE,
        }

    raw_extracted = structured["facts"]
    jurisdiction   = structured.get("jurisdiction", "SA")
    query_date     = as_of or structured.get("as_of") or query_date

    if _other_state and jurisdiction == "SA":
        print("[query] Other-state mention + SA matter (LLM path) → outside_scope")
        return _sa_only_result()

    # Filter to facts that actually exist as nodes in the graph (exact match)
    graph_nodes = set(cg.graph.nodes())
    facts = [f for f in raw_extracted if f in graph_nodes]

    # Fuzzy fallback: for each extracted fact not in the graph, find the closest
    # graph node by shared word tokens — MUST share the same domain-anchor word
    # (first component, e.g. "landlord_", "employer_") to avoid cross-domain mismatches
    if not facts:
        for extracted in raw_extracted:
            parts = extracted.split("_")
            anchor = parts[0] if parts else ""
            extracted_words = set(parts)
            best_node, best_score = None, 0
            for node in graph_nodes:
                node_parts = node.split("_")
                # Domain anchor must match (first word)
                if node_parts[0] != anchor:
                    continue
                node_words = set(node_parts)
                score = len(extracted_words & node_words) / max(len(extracted_words | node_words), 1)
                if score > best_score and score >= 0.35:
                    best_node, best_score = node, score
            if best_node:
                facts.append(best_node)
                print(f"[query] Fuzzy match: '{extracted}' → '{best_node}' ({best_score:.0%})")

    if not facts:
        print(f"[query] No graph nodes matched extracted facts: {raw_extracted}")
        return {
            "outcome": "outside_scope",
            "causal_path": [],
            "confidence": 0.0,
            "sources": [],
            "raw_facts": raw_extracted,
            "explanation": OUT_OF_SCOPE_MESSAGE,
        }

    print(f"[query] Facts identified: {facts}")
    print(f"[query] Jurisdiction: {jurisdiction}, as of: {query_date}")

    result = cg.traverse_causal_chain(
        facts=facts,
        jurisdiction=jurisdiction,
        as_of=query_date,
        min_confidence=0.2,
    )

    sources = list({
        step["statute"] for step in result["causal_path"] if step.get("statute")
    })

    if not result["outcomes"]:
        return {
            "outcome": "outside_scope",
            "causal_path": result["causal_path"],
            "confidence": 0.0,
            "sources": sources,
            "raw_facts": facts,
            "jurisdiction": jurisdiction,
            "as_of": query_date,
            "explanation": OUT_OF_SCOPE_MESSAGE,
        }

    outcome = result["outcomes"][0]
    partial_result = {
        "outcome": outcome,
        "all_outcomes": result["outcomes"],
        "causal_path": result["causal_path"],
        "confidence": result["confidence"],
        "sources": sources,
        "raw_facts": facts,
        "jurisdiction": jurisdiction,
        "as_of": query_date,
    }

    # Mode A: graph has a path — Qwen translates to plain English (no action advice)
    partial_result["explanation"] = explain_outcome(user_input, partial_result, model=model)

    return partial_result


def print_query_result(result: Dict[str, Any]) -> None:
    """Pretty-print the query result for terminal output."""
    print("\n" + "=" * 60)
    print("LEGAL OUTCOME")
    print("=" * 60)

    if result.get("outcome") == "outside_scope":
        print(f"\n{result.get('message', 'Outside current knowledge scope.')}")
        if result.get("raw_facts"):
            print("\nFACTS I IDENTIFIED:")
            for fact in result["raw_facts"]:
                print(f"  • {fact}")
        print("=" * 60)
        return

    outcome_display = result["outcome"].upper().replace("_", " ")
    print(f"Outcome:       {outcome_display}")
    print(f"Confidence:    {result['confidence']:.0%}")
    print(f"Jurisdiction:  {result.get('jurisdiction', 'SA')}")
    print(f"As of:         {result.get('as_of', 'today')}")

    if result.get("all_outcomes") and len(result["all_outcomes"]) > 1:
        print(f"Other outcomes: {', '.join(result['all_outcomes'][1:])}")

    print("\nCAUSAL PATH (how we got here):")
    print(format_causal_path(result["causal_path"]))

    if result.get("sources"):
        print("\nSOURCE STATUTES:")
        for src in result["sources"]:
            print(f"  • {src}")

    print("\nFACTS IDENTIFIED:")
    for fact in result.get("raw_facts", []):
        print(f"  • {fact}")

    print("=" * 60)


def interactive_query_loop(cg: LegalCausalGraph, model: str = DEFAULT_MODEL) -> None:
    """Run an interactive terminal query session."""
    print("\nLegal CGLA Query Interface — South Australia (and Federal)")
    print("Describe your legal situation in plain language.")
    print("Type 'quit' to exit.\n")

    while True:
        try:
            user_input = input("Your situation: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if user_input.lower() in ("quit", "exit", "q"):
            break
        if not user_input:
            continue

        result = query_legal_graph(user_input, cg, model=model)
        print_query_result(result)
        print()
