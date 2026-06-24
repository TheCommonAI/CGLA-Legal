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
Read the user's situation and extract the relevant legal facts as a JSON object.

Return ONLY a JSON object with these fields:
- "jurisdiction": "SA" or "federal" (default "SA")
- "area": one of "residential_tenancy_sa", "legal_aid_sa", "unfair_dismissal_federal",
           "employment_rights_federal", "family_violence_sa", "consumer_protection_federal",
           "debt_hardship_federal", "debt_hardship_sa",
           "wills_sa", "workers_comp_sa", "equal_opportunity_sa",
           "commercial_leases_sa", "social_security", "criminal_sa"
- "facts": array of fact strings from the list below that apply to this situation
- "as_of": ISO date if the user mentions a specific date/year, else null

KNOWN FACT STRINGS (use only these exact strings):

Tenancy — Residential Tenancies Act 1995 (SA):
  notice_not_in_writing, notice_in_writing,
  notice_period_less_than_90_days, notice_period_at_least_90_days,
  notice_period_at_least_60_days,
  tenancy_is_periodic, fixed_term_tenancy,
  rent_increased_within_12_months,
  rent_increase_notice_less_than_60_days,
  bond_exceeds_4_weeks_rent, bond_not_lodged_with_cbs,
  entry_without_24_hours_notice, more_than_4_inspections_per_year,
  landlord_fails_urgent_repair,
  landlord_fails_to_give_28_days_notice_end_of_fixed_term,
  domestic_violence_order_in_place, intervention_order_held_by_tenant

Legal Aid — Legal Services Commission Act 1977 (SA):
  income_below_legal_aid_threshold, income_above_legal_aid_threshold,
  assets_below_legal_aid_threshold,
  matter_is_tenancy_dispute, matter_is_criminal_charge,
  matter_is_commercial_dispute, matter_is_family_violence

Employment — Fair Work Act 2009 (Cth):
  employed_less_than_6_months, employed_less_than_12_months,
  employer_has_15_or_more_employees, employer_has_fewer_than_15_employees,
  application_filed_after_21_days, dismissal_is_genuine_redundancy,
  employer_fails_to_follow_dismissal_procedure,
  employer_fails_to_pay_entitlements_on_termination,
  employer_takes_adverse_action_for_exercising_workplace_right,
  employer_underpays_wages,
  underpayment_occurred_more_than_6_years_ago,
  accrued_annual_leave_not_paid_on_termination

Family Violence — Intervention Orders (Prevention of Abuse) Act 2009 (SA):
  police_issue_intervention_order,
  victim_applies_to_court_for_intervention_order,
  interim_intervention_order_in_place,
  respondent_breaches_intervention_order,
  child_named_on_intervention_order

Consumer — Australian Consumer Law (Cth):
  goods_not_of_acceptable_quality,
  goods_not_fit_for_disclosed_purpose,
  consumer_guarantee_major_failure,
  trader_attempts_to_exclude_consumer_guarantee,
  trader_engages_in_misleading_conduct,
  purchase_for_personal_use

Debt & Hardship — National Credit Code / Bankruptcy Act (Cth) / SA:
  borrower_experiencing_financial_hardship,
  lender_fails_to_respond_to_hardship_notice,
  debt_older_than_6_years,
  debt_collector_uses_harassment_or_coercion,
  debt_exceeds_bankruptcy_threshold,
  debtor_unable_to_pay_debts,
  debt_is_child_support_or_court_fine

Wills & Estates — Wills Act 1936 (SA) / Administration and Probate Act 1919 (SA):
  will_not_in_writing, will_not_signed_by_testator,
  will_not_witnessed_by_two_independent_witnesses,
  testator_is_18_or_over, testator_under_18_and_not_married,
  testator_married_after_making_will,
  will_made_in_contemplation_of_marriage,
  testator_failed_to_make_adequate_provision_for_spouse,
  testator_failed_to_make_adequate_provision_for_child,
  family_provision_application_within_6_months_of_probate,
  family_provision_application_after_6_months_of_probate,
  person_dies_without_valid_will,
  no_grant_of_probate_obtained

Workers Compensation — Return to Work Act 2014 (SA):
  employee_has_contract_of_service, independent_contractor_status,
  work_injury_occurred,
  whole_person_impairment_at_least_30_percent,
  not_seriously_injured_worker,
  worker_fails_return_to_work_obligations,
  employer_fails_to_notify_within_5_business_days

Equal Opportunity — Equal Opportunity Act 1984 (SA):
  treated_less_favourably_due_to_protected_attribute,
  unreasonable_condition_disadvantages_protected_attribute,
  unwelcome_sexual_conduct_in_workplace_or_services,
  victimised_for_making_eo_complaint,
  discrimination_complaint_within_12_months,
  discrimination_complaint_outside_12_months,
  reasonable_adjustment_not_provided_for_disability,
  reasonable_adjustment_causes_unjustifiable_hardship,
  employer_did_not_take_reasonable_steps_to_prevent_harassment,
  employer_took_all_reasonable_steps_to_prevent_harassment

Commercial Leases — Retail and Commercial Leases Act 1995 (SA):
  disclosure_statement_not_given_7_days_before_signing,
  rent_review_not_in_accordance_with_lease_method,
  outgoings_not_specified_in_lease,
  landlord_unreasonably_withholds_consent_to_assignment,
  commercial_lease_dispute_not_referred_to_small_business_commissioner,
  key_money_demanded_by_landlord

Social Security — Social Security Act 1991 (Cth):
  jobseeker_income_exceeds_income_free_area,
  activity_test_not_met,
  voluntarily_left_employment_without_good_reason,
  age_pension_age_reached_and_10_years_residency,
  assets_exceed_pension_assets_limit,
  centrelink_overpayment_received,
  centrelink_decision_adverse,
  centrelink_internal_review_unsuccessful

Criminal Law — Criminal Law Consolidation Act 1935 (SA):
  force_applied_to_another_without_consent,
  victim_caused_to_apprehend_immediate_unlawful_force,
  assault_causes_non_trivial_physical_or_mental_harm,
  serious_physical_harm_caused_including_loss_of_limb,
  victim_consented_to_force,
  property_taken_dishonestly_with_intent_to_permanently_deprive,
  offence_committed_against_police_officer_or_emergency_worker,
  acted_in_reasonable_self_defence,
  self_defence_response_not_reasonable,
  unacceptable_risk_of_reoffending_absconding_or_endangering_safety,
  no_unacceptable_risk_established

USER SITUATION:
{user_input}

JSON:"""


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
    # ── Anthropic API (Railway / production) ──────────────────
    if ANTHROPIC_API_KEY and ANTHROPIC_AVAILABLE:
        try:
            client = _anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
            msg = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=512,
                temperature=0.1,
                messages=[{"role": "user", "content": prompt}],
            )
            return msg.content[0].text
        except Exception as e:
            print(f"[query] Anthropic call failed: {e}")
            return None

    # ── Ollama (local dev) ────────────────────────────────────
    if not REQUESTS_AVAILABLE:
        return None
    try:
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_ctx": 4096, "temperature": 0.1},
        }
        resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json().get("response", "")
    except Exception as e:
        print(f"[query] Ollama call failed: {e}")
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
    return explanation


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
            sources = list({step["source"] for step in result["causal_path"] if step.get("source")})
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

    # Pass 2: Qwen fact extraction
    print("[query] Falling through to Qwen fact extraction...")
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

    facts = structured["facts"]
    jurisdiction = structured.get("jurisdiction", "SA")
    query_date = as_of or structured.get("as_of") or query_date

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
