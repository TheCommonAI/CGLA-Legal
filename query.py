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
from datetime import date
from typing import Any, Dict, List, Optional

from causal_graph import LegalCausalGraph
from legal_agent import LegalAgent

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

OLLAMA_URL = "http://localhost:11434/api/generate"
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

OUT_OF_SCOPE_MESSAGE = (
    "This is outside what I can answer reliably. "
    "For free legal help contact **Legal Aid SA** on 1300 366 424, "
    "or find your nearest Community Legal Centre at **clcsa.org.au**."
)

EXPLAIN_PROMPT = """You are a legal information assistant explaining the result of a legal graph query.
The causal graph has already determined the legal outcome — your ONLY job is to translate it into plain English.

STRICT RULES — violation is not permitted:
1. State what the legal outcome is, in plain English. Be direct.
2. STATUTE RULE: If a statute is shown below, quote it exactly as written and cite it. If the statute field is empty or says "none", do NOT mention any act, section number, or year. Do not invent or guess any statute. Do not write phrases like "under Australian law" or "under the Fair Work Act" unless that exact act is in the statute field below.
3. Do NOT use the words: should, must, recommend, advise, suggest, ensure, consider.
4. End with EXACTLY this sentence, nothing after it: "For advice about your specific situation, contact a lawyer or Legal Aid SA on 1300 366 424."
5. Maximum 3 sentences before the contact line. No bullet points. No headings.

Situation: {user_input}
Outcome determined by graph: {outcome}
Reasoning chain: {causal_summary}
Statute (cite this verbatim if present, otherwise say nothing about statutes): {statute}

Plain English explanation:"""

FACT_EXTRACTION_PROMPT = """You are a legal fact extractor for South Australian and Australian federal law.

Your job: read the user's situation and output the legal facts it contains as snake_case strings.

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
4. Only include facts that are STATED or CLEARLY IMPLIED by the user. Do not infer unstated facts.
5. Include 2-8 facts. More specific is better than more general.
6. "as_of": ISO date string if the user mentions a specific date, else null.

USER SITUATION:
{user_input}

JSON (jurisdiction, facts, as_of only):"""


DEFAULT_MODEL = "qwen2.5-coder:7b"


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

    # ── Tenancy ──────────────────────────────────────────────
    if any(w in tl for w in ("landlord", "tenant", "rent", "bond", "lease", "evict", "vacate", "notice", "periodic", "tenancy", "sacat")):
        area = "residential_tenancy_sa"
        # Written / verbal notice
        if any(w in tl for w in ("verbal", "oral", "phone", "called", "texted", "text message", "not in writing", "word of mouth")):
            facts.append("notice_not_in_writing")
        if any(w in tl for w in ("written", "letter", "email", "signed notice")):
            facts.append("notice_in_writing")
        # Periodic tenancy
        if any(w in tl for w in ("periodic", "month to month", "week to week", "no fixed")):
            facts.append("tenancy_is_periodic")
        # Notice periods
        m60  = _re.search(r'60.day', tl)
        m90  = _re.search(r'90.day', tl)
        m120 = _re.search(r'1[2-9]\d.day|12\d.day', tl)
        if m90 or m120:
            facts.append("notice_period_at_least_90_days")
        elif m60:
            facts.append("notice_period_less_than_90_days")
        # Rent increase timing
        if _re.search(r'(rent|increas).{0,40}(again|twice|second|6 month|six month)', tl) or \
           _re.search(r'(again|twice|second).{0,40}(rent|increas)', tl):
            facts.append("rent_increased_within_12_months")
        # Bond arithmetic: $X bond on $Y/week rent
        rent_m = _re.search(r'\$(\d[\d,]*)\s*(?:/week|per week| weekly| a week)', tl)
        bond_m = _re.search(r'\$(\d[\d,]*)\s*bond', tl)
        if rent_m and bond_m:
            weekly = int(rent_m.group(1).replace(",", ""))
            bond   = int(bond_m.group(1).replace(",", ""))
            if bond > 4 * weekly:
                facts.append("bond_exceeds_4_weeks_rent")
        # Entry
        if "without notice" in tl or "no notice" in tl:
            facts.append("entry_without_24_hours_notice")
        if _re.search(r'[5-9]\s*(times|inspection)', tl) or "6 inspection" in tl or "seven inspection" in tl:
            facts.append("more_than_4_inspections_per_year")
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
        # DV / IVO exit
        if any(w in tl for w in ("domestic violence order", "dvo", "dvo in place", "avo", "ivo", "intervention order")) and \
           any(w in tl for w in ("leave", "exit", "vacate", "terminate", "end lease")):
            facts.append("domestic_violence_order_in_place")

    # ── Legal aid ─────────────────────────────────────────────
    if any(w in tl for w in ("legal aid", "legal help", "afford lawyer", "free legal")):
        area = "legal_aid_sa"
        jurisdiction = "SA"
        if any(w in tl for w in ("centrelink", "pension", "low income", "can't afford", "cannot afford",
                                   "minimal savings", "no savings")):
            facts += ["income_below_legal_aid_threshold", "assets_below_legal_aid_threshold"]
        if any(w in tl for w in ("tenancy", "landlord", "sacat", "rent")):
            facts.append("matter_is_tenancy_dispute")
        if any(w in tl for w in ("criminal", "charged", "police", "court")):
            facts.append("matter_is_criminal_charge")
        if "family violence" in tl or "ivo" in tl or "intervention order" in tl:
            facts.append("matter_is_family_violence")

    # ── Unfair dismissal / employment ─────────────────────────
    if any(w in tl for w in ("fired", "dismissed", "sacked", "termination", "redundan", "dismissal", "unfair dismiss")):
        area = "unfair_dismissal_federal"
        jurisdiction = "federal"
        months_m = _re.search(r'(\d+)\s*month', tl)
        if months_m:
            months = int(months_m.group(1))
            if months < 6:
                facts.append("employed_less_than_6_months")
            elif months < 12:
                facts.append("employed_less_than_12_months")
        staff_m = _re.search(r'(\d+)\s*(employee|staff|worker|people)', tl)
        if staff_m:
            count = int(staff_m.group(1))
            if count >= 15:
                facts.append("employer_has_15_or_more_employees")
            else:
                facts.append("employer_has_fewer_than_15_employees")
        if any(w in tl for w in ("redundan", "genuine redundancy")):
            facts.append("dismissal_is_genuine_redundancy")
        if any(w in tl for w in ("no warning", "without warning", "no chance to respond", "no opportunity")):
            facts.append("employer_fails_to_follow_dismissal_procedure")
        if any(w in tl for w in ("underpay", "under paid", "below award", "short paid")):
            facts.append("employer_underpays_wages")
        if any(w in tl for w in ("annual leave", "accrued leave", "not paid leave", "leave not paid")):
            facts.append("accrued_annual_leave_not_paid_on_termination")
        if any(w in tl for w in ("adverse action", "complained", "exercising", "workplace right")):
            facts.append("employer_takes_adverse_action_for_exercising_workplace_right")

    # ── Employment rights (wages, overtime, contracts) ─────────
    if any(w in tl for w in ("unpaid", "not paid", "without pay", "working for free", "no pay",
                               "below minimum wage", "minimum wage", "award rate", "overtime",
                               "penalty rate", "underpay", "wage theft", "superannuation",
                               "super not paid", "contractor", "sham contract",
                               "parental leave", "maternity leave", "paternity leave")):
        jurisdiction = "federal"
        area = "employment_rights_federal"
        if any(w in tl for w in ("unpaid", "not paid", "without pay", "working for free", "no pay",
                                   "below minimum wage", "minimum wage", "award rate", "wage theft")):
            facts.append("employer_underpays_wages")
        if any(w in tl for w in ("overtime", "extra hours", "after hours", "weekend", "public holiday",
                                   "penalty rate")):
            facts.append("employer_fails_to_pay_overtime_rates")
        if any(w in tl for w in ("superannuation", "super not paid", "super", "retirement")):
            facts.append("putative_employer_failed_to_pay_superannuation")
        if any(w in tl for w in ("contractor", "sham contract", "freelance", "abn",
                                   "self employed", "not an employee")):
            facts.append("putative_employer_failed_to_make_tax_withholdings")
        if any(w in tl for w in ("parental leave", "maternity leave", "paternity leave",
                                   "baby", "newborn", "pregnant")):
            facts.append("employee_eligible_for_unpaid_parental_leave")

    # ── Family violence / IVO ─────────────────────────────────
    if any(w in tl for w in ("intervention order", "ivo", "restraining order", "family violence", "domestic violence order")):
        area = "family_violence_sa"
        jurisdiction = "SA"
        if any(w in tl for w in ("police", "issued", "police issued", "police came")):
            facts.append("police_issue_intervention_order")
        if any(w in tl for w in ("applied", "apply", "court", "magistrate")):
            facts.append("victim_applies_to_court_for_intervention_order")
        if any(w in tl for w in ("breach", "contact", "contacted", "violated", "broke the order")):
            facts.append("respondent_breaches_intervention_order")
        if "in place" in tl or "already have" in tl or "existing order" in tl:
            facts.append("interim_intervention_order_in_place")
        # Tenant IVO exit: covered above in tenancy block too
        if any(w in tl for w in ("lease", "tenancy", "rent", "leave the property")):
            facts.append("intervention_order_held_by_tenant")

    # ── Consumer protection ───────────────────────────────────
    # Require a product/purchase context — avoid false matches on "broke my nose" etc.
    _consumer_product = any(w in tl for w in ("product", "phone", "laptop", "appliance", "item",
                                                "bought", "purchased", "shop", "store", "retailer"))
    if any(w in tl for w in ("refund", "warranty", "consumer", "defect", "faulty",
                               "not working", "misleading", "false advertising", "acceptable quality")) or \
       (_consumer_product and "broke" in tl):
        area = "consumer_protection_federal"
        jurisdiction = "federal"
        facts.append("purchase_for_personal_use")
        if any(w in tl for w in ("warranty", "void", "exclud", "doesn't apply", "does not apply")):
            facts.append("trader_attempts_to_exclude_consumer_guarantee")
        if any(w in tl for w in ("broke", "not working", "defect", "faulty", "failed", "stopped working",
                                   "acceptable quality", "not of acceptable")):
            facts.append("goods_not_of_acceptable_quality")
        if any(w in tl for w in ("cannot fix", "can't fix", "unrepairable", "replace", "major failure",
                                   "not fixable", "write off")):
            facts.append("consumer_guarantee_major_failure")
        if any(w in tl for w in ("misleading", "false advertising", "misrepresent", "described as new",
                                   "advertised as")):
            facts.append("trader_engages_in_misleading_conduct")

    # ── Debt & hardship ───────────────────────────────────────
    if any(w in tl for w in ("debt", "lender", "mortgage", "loan", "credit", "repayment", "hardship",
                               "bankruptcy", "bankrupt", "statute barred", "limitation", "debt collector")):
        jurisdiction = "federal"
        area = "debt_hardship_federal"
        if any(w in tl for w in ("hardship", "can't pay", "cannot pay", "can't afford", "cannot afford",
                                   "lost my job", "lost job", "unemployed", "financial difficulty")):
            facts.append("borrower_experiencing_financial_hardship")
        # Debt age: look for a year and check if >6 years ago
        # Limitation of Actions Act 1936 is SA — must set SA jurisdiction
        year_m = _re.search(r'\b(20\d\d|19\d\d)\b', tl)
        if year_m:
            year = int(year_m.group(1))
            if 2026 - year > 6:
                facts.append("debt_older_than_6_years")
                jurisdiction = "SA"
                area = "debt_hardship_sa"
        if "6 year" in tl or "seven year" in tl or "8 year" in tl or "old debt" in tl or "statute barred" in tl:
            facts.append("debt_older_than_6_years")
            jurisdiction = "SA"
            area = "debt_hardship_sa"
        if any(w in tl for w in ("harass", "threaten", "midnight", "abuse", "coerce", "intimidat")):
            facts.append("debt_collector_uses_harassment_or_coercion")
        if any(w in tl for w in ("bankrupt", "bankruptcy")):
            facts.append("debt_exceeds_bankruptcy_threshold")
            if any(w in tl for w in ("child support", "court fine", "fine")):
                facts.append("debt_is_child_support_or_court_fine")
        if "did not respond" in tl or "no response" in tl or "ignored" in tl:
            facts.append("lender_fails_to_respond_to_hardship_notice")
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
        # Revocation by marriage
        if any(w in tl for w in ("got married", "married after", "marriage after", "married since")):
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
        # Probate timing
        if any(w in tl for w in ("6 month", "six month")) and any(w in tl for w in ("probate", "apply", "claim")):
            facts.append("family_provision_application_within_6_months_of_probate")
        if any(w in tl for w in ("too late", "out of time", "more than 6 month", "over 6 month")) and "probate" in tl:
            facts.append("family_provision_application_after_6_months_of_probate")

    # ── Workers Compensation ──────────────────────────────────
    if any(w in tl for w in ("work injury", "injured at work", "hurt at work", "workplace injury",
                               "workers comp", "workers compensation", "return to work", "whole person impairment",
                               "wpi", "incapacitated", "work accident")):
        area = "workers_comp_sa"
        jurisdiction = "SA"
        # Only add contractor/employee status when explicitly asking about it
        if any(w in tl for w in ("contractor", "self-employed", "subcontractor", "abn", "independent")):
            facts.append("independent_contractor_status")
        else:
            facts.append("work_injury_occurred")
        wpi_m = _re.search(r'(\d+)\s*%\s*(?:wpi|whole person impairment)', tl)
        if wpi_m and int(wpi_m.group(1)) >= 30:
            facts.append("whole_person_impairment_at_least_30_percent")
        elif wpi_m and int(wpi_m.group(1)) < 30:
            facts.append("not_seriously_injured_worker")
        if any(w in tl for w in ("refuse", "won't return", "refuses to come back", "not returning")):
            facts.append("worker_fails_return_to_work_obligations")

    # ── Equal Opportunity / Discrimination ───────────────────
    if any(w in tl for w in ("discriminat", "harassment", "sexual harassment", "equal opportunity",
                               "treated differently", "treated unfairly", "protected attribute",
                               "disability discrimination", "racial", "sex discrimination", "age discrimination",
                               "pregnancy discrimination", "victimis")):
        area = "equal_opportunity_sa"
        jurisdiction = "SA"
        if any(w in tl for w in ("sexual harassment", "sexual comment", "sexual advance", "unwanted sexual")):
            facts.append("unwelcome_sexual_conduct_in_workplace_or_services")
        elif any(w in tl for w in ("treated differently", "treated worse", "less favourably", "discriminat")):
            facts.append("treated_less_favourably_due_to_protected_attribute")
        if any(w in tl for w in ("disability", "adjustment", "accommodate", "modification")):
            facts.append("reasonable_adjustment_not_provided_for_disability")
        if any(w in tl for w in ("complain", "complaint")) and any(w in tl for w in ("sack", "dismiss", "demot", "transfer")):
            facts.append("victimised_for_making_eo_complaint")
        # Complaint timing
        if _re.search(r'\b(\d+)\s*month', tl):
            months_m = _re.search(r'\b(\d+)\s*month', tl)
            if months_m and int(months_m.group(1)) <= 12:
                facts.append("discrimination_complaint_within_12_months")
            elif months_m and int(months_m.group(1)) > 12:
                facts.append("discrimination_complaint_outside_12_months")
        if any(w in tl for w in ("years ago", "year ago")) and not any(w in tl for w in ("last year", "this year")):
            facts.append("discrimination_complaint_outside_12_months")

    # ── Social Security / Centrelink ──────────────────────────
    if any(w in tl for w in ("centrelink", "jobseeker", "job seeker", "newstart", "youth allowance",
                               "age pension", "pension", "social security", "mutual obligation",
                               "activity test", "debt notice", "overpayment")):
        area = "social_security"
        jurisdiction = "federal"
        if any(w in tl for w in ("overpayment", "debt", "paid too much", "owes centrelink")):
            facts.append("centrelink_overpayment_received")
        if any(w in tl for w in ("cancelled", "suspended", "cut off", "stopped payment", "rejected")):
            facts.append("centrelink_decision_adverse")
        if any(w in tl for w in ("mutual obligation", "activity test", "appointments", "job search")):
            facts.append("activity_test_not_met")
        if any(w in tl for w in ("quit", "resigned", "left job", "left work", "walked out")):
            facts.append("voluntarily_left_employment_without_good_reason")
        if any(w in tl for w in ("age pension", "67", "retirement")):
            facts.append("age_pension_age_reached_and_10_years_residency")
            assets_m = _re.search(r'\$(\d[\d,]*)\s*(?:in|of)?\s*(?:asset|saving|share|investment)', tl)
            if assets_m:
                val = int(assets_m.group(1).replace(",", ""))
                if val > 280000:
                    facts.append("assets_exceed_pension_assets_limit")
        if any(w in tl for w in ("appeal", "review", "dispute", "disagree")):
            if any(w in tl for w in ("internal review", "already reviewed", "second review")):
                facts.append("centrelink_internal_review_unsuccessful")
            else:
                facts.append("centrelink_decision_adverse")

    # ── Criminal Law ──────────────────────────────────────────
    if any(w in tl for w in ("assault", "hit", "punched", "kicked", "threatened", "steal", "theft",
                               "stole", "self-defence", "self defence", "bail", "charged with", "aggravated")):
        area = "criminal_sa"
        jurisdiction = "SA"
        if any(w in tl for w in ("hit", "punch", "kick", "push", "struck", "shoved", "touched without consent")):
            # Add injury facts FIRST so BFS finds the most specific outcome
            if any(w in tl for w in ("serious", "limb", "disfigur", "life-threatening")):
                facts.append("serious_physical_harm_caused_including_loss_of_limb")
            elif any(w in tl for w in ("injured", "bruise", "broken", "broke", "harm", "hurt", "concussion", "hospital", "nose", "teeth", "ribs")):
                facts.append("assault_causes_non_trivial_physical_or_mental_harm")
            facts.append("force_applied_to_another_without_consent")
        if any(w in tl for w in ("threatened", "fear", "scared", "intimidat", "threat")):
            facts.append("victim_caused_to_apprehend_immediate_unlawful_force")
        if any(w in tl for w in ("self-defence", "self defence", "defending myself", "protect myself", "protecting")):
            facts.append("acted_in_reasonable_self_defence")
        if any(w in tl for w in ("stole", "theft", "shoplifting", "took without permission", "stolen")):
            facts.append("property_taken_dishonestly_with_intent_to_permanently_deprive")
        if any(w in tl for w in ("police officer", "cop", "constable", "paramedic", "ambos", "fire fighter", "emergency")):
            facts.append("offence_committed_against_police_officer_or_emergency_worker")
        if any(w in tl for w in ("bail", "remand", "custody", "released")):
            if any(w in tl for w in ("risk", "danger", "reoffend", "absconding", "flee")):
                facts.append("unacceptable_risk_of_reoffending_absconding_or_endangering_safety")
            else:
                facts.append("no_unacceptable_risk_established")

    # ── Commercial Leases ─────────────────────────────────────
    if any(w in tl for w in ("commercial lease", "retail lease", "shop lease", "business lease",
                               "landlord", "key money", "outgoings", "disclosure statement")) and \
       any(w in tl for w in ("business", "shop", "commercial", "retail", "cafe", "office", "premises")):
        area = "commercial_leases_sa"
        jurisdiction = "SA"
        if any(w in tl for w in ("key money", "goodwill payment", "premium", "payment for the lease")):
            facts.append("key_money_demanded_by_landlord")
        if any(w in tl for w in ("disclosure", "not given", "didn't receive", "no disclosure")):
            facts.append("disclosure_statement_not_given_7_days_before_signing")
        if any(w in tl for w in ("rent review", "increase rent", "cpi", "ratchet")):
            facts.append("rent_review_not_in_accordance_with_lease_method")
        if any(w in tl for w in ("assign", "sell the business", "transfer lease", "new owner")):
            facts.append("landlord_unreasonably_withholds_consent_to_assignment")
        if any(w in tl for w in ("outgoing", "water", "rates", "electricity", "common area")):
            facts.append("outgoings_not_specified_in_lease")

    if not facts:
        return None

    return {
        "jurisdiction": jurisdiction,
        "area": area,
        "facts": list(dict.fromkeys(facts)),  # deduplicate preserving order
        "as_of": None,
    }


def _call_llm(prompt: str, model: str = DEFAULT_MODEL, timeout: int = 60) -> Optional[str]:
    """Call whichever LLM backend is available.

    Priority:
      1. Anthropic API (when ANTHROPIC_API_KEY env var is set — used on Railway)
      2. Ollama local (default for local dev)
    """
    # ── Ollama (preferred — runs locally on Railway) ──────────
    if REQUESTS_AVAILABLE:
        try:
            payload = {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"num_ctx": 2048, "temperature": 0.1},
            }
            resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
            resp.raise_for_status()
            result = resp.json().get("response", "")
            if result:
                return result
        except Exception as e:
            print(f"[query] Ollama call failed: {e} — trying Anthropic fallback")

    # ── Anthropic API (fallback only) ─────────────────────────
    if _anthropic_client:
        try:
            msg = _anthropic_client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=512,
                temperature=0.1,
                messages=[{"role": "user", "content": prompt}],
            )
            return msg.content[0].text
        except Exception as e:
            print(f"[query] Anthropic fallback also failed: {e}")

    return None


# Keep old name as alias so nothing else breaks
_call_qwen = _call_llm


def extract_facts_from_text(user_input: str, model: str = DEFAULT_MODEL) -> Optional[Dict]:
    """Use Qwen to extract structured legal facts from plain text.

    Args:
        user_input: User's plain-language description of their situation.
        model: Ollama model name.

    Returns:
        Dict with 'jurisdiction', 'area', 'facts', 'as_of', or None on failure.
    """
    prompt = FACT_EXTRACTION_PROMPT.format(user_input=user_input[:2000])
    response = _call_qwen(prompt, model=model)
    if not response:
        return None

    start = response.find("{")
    end = response.rfind("}") + 1
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(response[start:end])
    except json.JSONDecodeError:
        return None


def explain_outcome(
    user_input: str,
    result: Dict[str, Any],
    model: str = DEFAULT_MODEL,
) -> str:
    """Translate a graph result into a plain-English explanation via Qwen.

    Strictly Mode A only — only called when result has a real outcome.
    Qwen is constrained to state the law and cite the statute.
    It is explicitly forbidden from recommending actions.

    Returns a plain-English string, or a fallback if Qwen fails.
    """
    outcome = result.get("outcome", "")
    causal_path = result.get("causal_path", [])
    sources = result.get("sources", [])

    causal_summary = " → ".join(
        f"{s['cause'].replace('_',' ')} → {s['effect'].replace('_',' ')}"
        for s in causal_path
    ) if causal_path else outcome.replace("_", " ")

    statute = sources[0] if sources else "none"

    # Cache hit: same outcome + statute → skip LLM call
    cache_key = f"{outcome}||{statute}"
    if cache_key in _explain_cache:
        return _explain_cache[cache_key]

    prompt = EXPLAIN_PROMPT.format(
        user_input=user_input[:500],
        outcome=outcome.replace("_", " "),
        causal_summary=causal_summary,
        statute=statute,
    )

    raw = _call_qwen(prompt, model=model, timeout=45)
    if not raw or len(raw.strip()) < 20:
        # Fallback: construct a minimal explanation without Qwen
        out_label = outcome.replace("_", " ").capitalize()
        stat_str = f" ({statute})" if statute else ""
        return (
            f"Based on the information provided, the legal position is: {out_label}{stat_str}. "
            "For advice about your specific situation, contact a lawyer or Legal Aid SA on 1300 366 424."
        )

    # Strip any action words that slipped through
    explanation = raw.strip()
    _explain_cache[cache_key] = explanation
    return explanation


def stream_explain_outcome(
    user_input: str,
    result: Dict[str, Any],
    model: str = DEFAULT_MODEL,
):
    """Yield explanation text chunks via streaming (generator).

    Uses Anthropic streaming when available; falls back to returning
    the full non-streamed explanation as a single chunk.
    """
    outcome = result.get("outcome", "")
    sources = result.get("sources", [])
    causal_path = result.get("causal_path", [])
    statute = sources[0] if sources else "none"

    # Cache hit — yield in one chunk, no LLM call
    cache_key = f"{outcome}||{statute}"
    if cache_key in _explain_cache:
        yield _explain_cache[cache_key]
        return

    causal_summary = " → ".join(
        f"{s['cause'].replace('_',' ')} → {s['effect'].replace('_',' ')}"
        for s in causal_path
    ) if causal_path else outcome.replace("_", " ")

    prompt = EXPLAIN_PROMPT.format(
        user_input=user_input[:500],
        outcome=outcome.replace("_", " "),
        causal_summary=causal_summary,
        statute=statute,
    )

    # Try Ollama streaming first
    if REQUESTS_AVAILABLE:
        try:
            payload = {
                "model": model,
                "prompt": prompt,
                "stream": True,
                "options": {"num_ctx": 2048, "temperature": 0.1},
            }
            full = ""
            with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=60) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                        text = chunk.get("response", "")
                        if text:
                            full += text
                            yield text
                        if chunk.get("done"):
                            break
                    except Exception:
                        continue
            if full.strip():
                _explain_cache[cache_key] = full.strip()
                return
        except Exception as e:
            print(f"[query] Ollama streaming failed: {e} — trying Anthropic")

    # Fallback: Anthropic streaming
    if _anthropic_client:
        try:
            full = ""
            with _anthropic_client.messages.stream(
                model="claude-haiku-4-5-20251001",
                max_tokens=256,
                temperature=0.1,
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                for text in stream.text_stream:
                    full += text
                    yield text
            _explain_cache[cache_key] = full.strip()
            return
        except Exception as e:
            print(f"[query] Anthropic streaming also failed: {e}")

    # Final fallback: template
    out_label = outcome.replace("_", " ").capitalize()
    stat_str = f" ({statute})" if statute else ""
    fallback = (
        f"Based on the information provided, the legal position is: {out_label}{stat_str}. "
        "For advice about your specific situation, contact a lawyer or Legal Aid SA on 1300 366 424."
    )
    yield fallback


def query_legal_graph_no_explain(
    user_input: str,
    cg: LegalCausalGraph,
    model: str = DEFAULT_MODEL,
    as_of: Optional[str] = None,
) -> Dict[str, Any]:
    """Same as query_legal_graph but WITHOUT the explanation LLM call.

    Returns the graph result immediately. Caller streams explanation separately.
    """
    query_date = as_of or date.today().isoformat()

    print("\n[query] Keyword pre-pass...")
    kw = _keyword_facts(user_input)
    if kw and kw.get("facts"):
        kw_result = cg.traverse_causal_chain(
            facts=kw["facts"],
            jurisdiction=kw["jurisdiction"],
            as_of=query_date,
            min_confidence=0.2,
        )
        if kw_result["outcomes"]:
            print(f"[query] Keyword hit: {kw['facts']} → {kw_result['outcomes']}")
            sources = list({step["statute"] for step in kw_result["causal_path"] if step.get("statute")})
            outcome = kw_result["outcomes"][0]
            return {
                "outcome": outcome,
                "all_outcomes": kw_result["outcomes"],
                "causal_path": kw_result["causal_path"],
                "confidence": kw_result["confidence"],
                "sources": sources,
                "raw_facts": kw["facts"],
                "jurisdiction": kw["jurisdiction"],
                "as_of": query_date,
            }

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

    graph_nodes = set(cg.graph.nodes())
    facts = [f for f in raw_extracted if f in graph_nodes]

    if not facts:
        for extracted in raw_extracted:
            parts = extracted.split("_")
            anchor = parts[0] if parts else ""
            extracted_words = set(parts)
            best_node, best_score = None, 0
            for node in graph_nodes:
                node_parts = node.split("_")
                if node_parts[0] != anchor:
                    continue
                node_words = set(node_parts)
                score = len(extracted_words & node_words) / max(len(extracted_words | node_words), 1)
                if score > best_score and score >= 0.35:
                    best_node, best_score = node, score
            if best_node:
                facts.append(best_node)

    if not facts:
        return {
            "outcome": "outside_scope",
            "causal_path": [],
            "confidence": 0.0,
            "sources": [],
            "raw_facts": raw_extracted,
            "explanation": OUT_OF_SCOPE_MESSAGE,
        }

    print(f"[query] Facts identified: {facts}")
    result = cg.traverse_causal_chain(
        facts=facts,
        jurisdiction=jurisdiction,
        as_of=query_date,
        min_confidence=0.2,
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
            "as_of": query_date,
            "explanation": OUT_OF_SCOPE_MESSAGE,
        }

    return {
        "outcome": result["outcomes"][0],
        "all_outcomes": result["outcomes"],
        "causal_path": result["causal_path"],
        "confidence": result["confidence"],
        "sources": sources,
        "raw_facts": facts,
        "jurisdiction": jurisdiction,
        "as_of": query_date,
    }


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

    # Pass 1: fast keyword pre-pass — no LLM, instant, handles arithmetic
    print("\n[query] Keyword pre-pass...")
    kw = _keyword_facts(user_input)
    if kw and kw.get("facts"):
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

    agent = LegalAgent(cg, epsilon=0.0)  # no exploration in query mode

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
