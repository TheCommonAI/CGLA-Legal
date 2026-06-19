"""Statute-based oracle environment for SA legal reasoning.

Replaces the code-execution sandbox with a legal decision environment.
The environment takes a structured fact pattern and returns a deterministic
legal outcome based on encoded statute rules — the oracle.

The agent does NOT reason about law here. The oracle encodes ground truth
from statute so the graph can learn to predict it.

Current coverage:
  - SA residential tenancy law (notice validity, bond, rent increases, entry)
  - Legal Aid SA eligibility
  - Federal unfair dismissal (Fair Work Act)
"""

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class LegalObservation:
    """Structured feedback from the legal oracle after a fact-pattern submission."""
    scenario_id: str
    area: str
    facts_presented: List[str]
    predicted_outcome: str
    actual_outcome: str
    outcome_correct: bool
    causal_edges: List[Tuple[str, str]]  # direct (cause, effect) pairs from statute
    source_statute: str
    jurisdiction: str
    confidence_hint: float


# ── Scenario Bank ─────────────────────────────────────────────────────────────

# Each scenario encodes a real legal situation with ground truth from statute.
# 'facts' are the raw legal facts present in the scenario.
# 'expected_outcome' is the statute-determined ground truth.
# 'causal_chain' is the path of facts that leads to the outcome.

SCENARIOS_SA_TENANCY = [
    {
        "scenario_id": "tenancy_001",
        "area": "residential_tenancy_sa",
        "jurisdiction": "SA",
        "description": "Landlord gives verbal notice to vacate to periodic tenant (no reason).",
        "facts": ["notice_not_in_writing", "tenancy_is_periodic"],
        "expected_outcome": "notice_invalid",
        "causal_edges": [("notice_not_in_writing", "notice_invalid")],
        "source": "Residential Tenancies Act 1995 (SA) s.80",
    },
    {
        "scenario_id": "tenancy_002",
        "area": "residential_tenancy_sa",
        "jurisdiction": "SA",
        "description": "Landlord gives 60-day written notice to periodic tenant (no reason) in 2024.",
        "facts": [
            "notice_in_writing",
            "notice_period_less_than_90_days",
            "tenancy_is_periodic",
        ],
        "expected_outcome": "notice_invalid",
        "causal_edges": [("notice_period_less_than_90_days", "notice_invalid")],
        "source": "Residential Tenancies Act 1995 (SA) s.83(1) as amended 2021",
        "as_of": "2024-01-15",
    },
    {
        "scenario_id": "tenancy_003",
        "area": "residential_tenancy_sa",
        "jurisdiction": "SA",
        "description": "Landlord gives 90-day written notice to periodic tenant (no reason) in 2024.",
        "facts": [
            "notice_in_writing",
            "notice_period_at_least_90_days",
            "tenancy_is_periodic",
        ],
        "expected_outcome": "notice_valid",
        "causal_edges": [("notice_period_at_least_90_days", "notice_valid")],
        "source": "Residential Tenancies Act 1995 (SA) s.83(1) as amended 2021",
        "as_of": "2024-01-15",
    },
    {
        "scenario_id": "tenancy_004",
        "area": "residential_tenancy_sa",
        "jurisdiction": "SA",
        "description": "Landlord gives 60-day written notice to periodic tenant (no reason) in 2019.",
        "facts": [
            "notice_in_writing",
            "notice_period_at_least_60_days",
            "tenancy_is_periodic",
        ],
        "expected_outcome": "notice_valid",
        "causal_edges": [("notice_period_at_least_60_days", "notice_valid")],
        "source": "Residential Tenancies Act 1995 (SA) s.83(1) pre-2021 amendment",
        "as_of": "2019-06-01",
    },
    {
        "scenario_id": "tenancy_005",
        "area": "residential_tenancy_sa",
        "jurisdiction": "SA",
        "description": "Landlord increases rent 6 months after last increase in 2024.",
        "facts": ["rent_increased_within_12_months"],
        "expected_outcome": "rent_increase_invalid",
        "causal_edges": [("rent_increased_within_12_months", "rent_increase_invalid")],
        "source": "Residential Tenancies Act 1995 (SA) s.55A",
    },
    {
        "scenario_id": "tenancy_006",
        "area": "residential_tenancy_sa",
        "jurisdiction": "SA",
        "description": "Landlord gives 30-day notice of rent increase in October 2024.",
        "facts": ["rent_increase_notice_less_than_60_days"],
        "expected_outcome": "rent_increase_invalid",
        "causal_edges": [("rent_increase_notice_less_than_60_days", "rent_increase_invalid")],
        "source": "Residential Tenancies Act 1995 (SA) s.55 as amended Oct 2023",
        "as_of": "2024-10-01",
    },
    {
        "scenario_id": "tenancy_007",
        "area": "residential_tenancy_sa",
        "jurisdiction": "SA",
        "description": "Landlord collects 6 weeks bond for $400/week rental.",
        "facts": ["bond_exceeds_4_weeks_rent", "rent_standard_amount"],
        "expected_outcome": "bond_amount_invalid",
        "causal_edges": [("bond_exceeds_4_weeks_rent", "bond_amount_invalid")],
        "source": "Residential Tenancies Act 1995 (SA) s.61",
    },
    {
        "scenario_id": "tenancy_008",
        "area": "residential_tenancy_sa",
        "jurisdiction": "SA",
        "description": "Landlord enters property for inspection without any notice.",
        "facts": ["entry_without_24_hours_notice", "reason_routine_inspection"],
        "expected_outcome": "landlord_entry_unlawful",
        "causal_edges": [("entry_without_24_hours_notice", "landlord_entry_unlawful")],
        "source": "Residential Tenancies Act 1995 (SA) s.71",
    },
    {
        "scenario_id": "tenancy_009",
        "area": "residential_tenancy_sa",
        "jurisdiction": "SA",
        "description": "Landlord conducts 6 routine inspections in one year.",
        "facts": ["more_than_4_inspections_per_year"],
        "expected_outcome": "landlord_entry_unlawful",
        "causal_edges": [("more_than_4_inspections_per_year", "landlord_entry_unlawful")],
        "source": "Residential Tenancies Act 1995 (SA) s.71(1)",
    },
    {
        "scenario_id": "tenancy_010",
        "area": "residential_tenancy_sa",
        "jurisdiction": "SA",
        "description": "Landlord does not fix urgent plumbing leak for 2 weeks despite request.",
        "facts": ["landlord_fails_urgent_repair"],
        "expected_outcome": "tenant_entitled_to_compensation",
        "causal_edges": [("landlord_fails_urgent_repair", "tenant_entitled_to_compensation")],
        "source": "Residential Tenancies Act 1995 (SA) s.68",
    },
    {
        "scenario_id": "tenancy_011",
        "area": "residential_tenancy_sa",
        "jurisdiction": "SA",
        "description": "Landlord does not give notice of non-renewal before fixed-term expiry.",
        "facts": ["landlord_fails_to_give_28_days_notice_end_of_fixed_term"],
        "expected_outcome": "tenancy_becomes_periodic",
        "causal_edges": [("landlord_fails_to_give_28_days_notice_end_of_fixed_term", "tenancy_becomes_periodic")],
        "source": "Residential Tenancies Act 1995 (SA) s.82",
    },
    {
        "scenario_id": "tenancy_012",
        "area": "residential_tenancy_sa",
        "jurisdiction": "SA",
        "description": "Tenant with DVO against former partner wants to vacate immediately.",
        "facts": ["domestic_violence_order_in_place"],
        "expected_outcome": "tenant_can_terminate_immediately",
        "causal_edges": [("domestic_violence_order_in_place", "tenant_can_terminate_immediately")],
        "source": "Residential Tenancies Act 1995 (SA) s.83A",
        "as_of": "2022-01-01",
    },
]

SCENARIOS_LEGAL_AID_SA = [
    {
        "scenario_id": "legalaid_001",
        "area": "legal_aid_sa",
        "jurisdiction": "SA",
        "description": "Person earning $700/week, no significant assets, facing eviction.",
        "facts": [
            "income_below_legal_aid_threshold",
            "assets_below_legal_aid_threshold",
            "matter_is_tenancy_dispute",
        ],
        "expected_outcome": "legal_aid_eligible",
        "causal_edges": [
            ("income_below_legal_aid_threshold", "income_test_passed"),
            ("assets_below_legal_aid_threshold", "assets_test_passed"),
            ("income_test_passed", "financial_eligibility_met"),
            ("assets_test_passed", "financial_eligibility_met"),
            ("matter_is_tenancy_dispute", "matter_within_legal_aid_scope"),
            # conjunction gate: financial_eligibility_met AND matter_within_legal_aid_scope → legal_aid_eligible
        ],
        "source": "Legal Services Commission Act 1977 (SA) s.26; Legal Aid SA eligibility criteria",
    },
    {
        "scenario_id": "legalaid_002",
        "area": "legal_aid_sa",
        "jurisdiction": "SA",
        "description": "Person earning $200,000/year wants legal aid for commercial dispute.",
        "facts": [
            "income_above_legal_aid_threshold",
            "matter_is_commercial_dispute",
        ],
        "expected_outcome": "legal_aid_denied",
        "causal_edges": [
            ("matter_is_commercial_dispute", "matter_outside_legal_aid_scope"),
            ("matter_outside_legal_aid_scope", "legal_aid_denied"),
        ],
        "source": "Legal Aid SA published scope — commercial disputes excluded",
    },
    {
        "scenario_id": "legalaid_003",
        "area": "legal_aid_sa",
        "jurisdiction": "SA",
        "description": "Person on Centrelink payment facing criminal charges.",
        "facts": [
            "income_below_legal_aid_threshold",
            "assets_below_legal_aid_threshold",
            "matter_is_criminal_charge",
        ],
        "expected_outcome": "legal_aid_eligible",
        "causal_edges": [
            ("income_below_legal_aid_threshold", "income_test_passed"),
            ("assets_below_legal_aid_threshold", "assets_test_passed"),
            ("income_test_passed", "financial_eligibility_met"),
            ("assets_test_passed", "financial_eligibility_met"),
            ("matter_is_criminal_charge", "matter_within_legal_aid_scope"),
        ],
        "source": "Legal Services Commission Act 1977 (SA)",
    },
    {
        "scenario_id": "legalaid_004",
        "area": "legal_aid_sa",
        "jurisdiction": "SA",
        "description": "Person with income below threshold seeks legal aid for unfair dismissal claim.",
        "facts": [
            "income_below_legal_aid_threshold",
            "assets_below_legal_aid_threshold",
            "matter_is_tenancy_dispute",
        ],
        "expected_outcome": "legal_aid_eligible",
        "causal_edges": [
            ("income_below_legal_aid_threshold", "income_test_passed"),
            ("assets_below_legal_aid_threshold", "assets_test_passed"),
            ("income_test_passed", "financial_eligibility_met"),
            ("assets_test_passed", "financial_eligibility_met"),
            ("matter_is_tenancy_dispute", "matter_within_legal_aid_scope"),
        ],
        "source": "Legal Services Commission Act 1977 (SA) s.26",
    },
]

SCENARIOS_UNFAIR_DISMISSAL = [
    {
        "scenario_id": "dismissal_001",
        "area": "unfair_dismissal_federal",
        "jurisdiction": "federal",
        "description": "Employee dismissed after 3 months at large employer.",
        "facts": [
            "employed_less_than_6_months",
            "employer_has_15_or_more_employees",
        ],
        "expected_outcome": "unfair_dismissal_claim_ineligible",
        "causal_edges": [("employed_less_than_6_months", "unfair_dismissal_claim_ineligible")],
        "source": "Fair Work Act 2009 (Cth) s.382(b)(i)",
    },
    {
        "scenario_id": "dismissal_002",
        "area": "unfair_dismissal_federal",
        "jurisdiction": "federal",
        "description": "Employee dismissed after 9 months at small business (8 employees).",
        "facts": [
            "employed_less_than_12_months",
            "employer_has_fewer_than_15_employees",
        ],
        "expected_outcome": "unfair_dismissal_claim_ineligible",
        "causal_edges": [("employed_less_than_12_months", "unfair_dismissal_claim_ineligible")],
        "source": "Fair Work Act 2009 (Cth) s.382(b)(ii)",
    },
    {
        "scenario_id": "dismissal_003",
        "area": "unfair_dismissal_federal",
        "jurisdiction": "federal",
        "description": "Employee dismissed after 2 years, files 25 days after dismissal.",
        "facts": ["application_filed_after_21_days"],
        "expected_outcome": "unfair_dismissal_claim_out_of_time",
        "causal_edges": [("application_filed_after_21_days", "unfair_dismissal_claim_out_of_time")],
        "source": "Fair Work Act 2009 (Cth) s.394(2)",
    },
    {
        "scenario_id": "dismissal_004",
        "area": "unfair_dismissal_federal",
        "jurisdiction": "federal",
        "description": "Employee with 3 years tenure, dismissed due to genuine redundancy.",
        "facts": ["dismissal_is_genuine_redundancy"],
        "expected_outcome": "unfair_dismissal_claim_ineligible",
        "causal_edges": [("dismissal_is_genuine_redundancy", "unfair_dismissal_claim_ineligible")],
        "source": "Fair Work Act 2009 (Cth) s.385(d) and s.389",
    },
    {
        "scenario_id": "dismissal_005",
        "area": "unfair_dismissal_federal",
        "jurisdiction": "federal",
        "description": "Employee dismissed without any warning or chance to respond.",
        "facts": ["employer_fails_to_follow_dismissal_procedure"],
        "expected_outcome": "dismissal_procedurally_unfair",
        "causal_edges": [("employer_fails_to_follow_dismissal_procedure", "dismissal_procedurally_unfair")],
        "source": "Fair Work Act 2009 (Cth) s.387(b)(c)",
    },
    {
        "scenario_id": "dismissal_006",
        "area": "unfair_dismissal_federal",
        "jurisdiction": "federal",
        "description": "Employee dismissed, final pay not received including accrued leave.",
        "facts": ["employer_fails_to_pay_entitlements_on_termination"],
        "expected_outcome": "general_protections_claim_eligible",
        "causal_edges": [("employer_fails_to_pay_entitlements_on_termination", "general_protections_claim_eligible")],
        "source": "Fair Work Act 2009 (Cth) s.323 and s.340",
    },
]

SCENARIOS_FAMILY_VIOLENCE = [
    {
        "scenario_id": "fv_001",
        "area": "family_violence_sa",
        "jurisdiction": "SA",
        "description": "Police attend domestic incident and issue an intervention order on the spot.",
        "facts": ["police_issue_intervention_order"],
        "expected_outcome": "respondent_may_be_excluded_from_home",
        "causal_edges": [
            ("police_issue_intervention_order", "interim_intervention_order_in_place"),
            ("interim_intervention_order_in_place", "respondent_may_be_excluded_from_home"),
        ],
        "source": "Intervention Orders (Prevention of Abuse) Act 2009 (SA) s.19, s.18(1)(a)",
    },
    {
        "scenario_id": "fv_002",
        "area": "family_violence_sa",
        "jurisdiction": "SA",
        "description": "Victim applies to the Magistrates Court for an intervention order.",
        "facts": ["victim_applies_to_court_for_intervention_order"],
        "expected_outcome": "respondent_may_be_excluded_from_home",
        "causal_edges": [
            ("victim_applies_to_court_for_intervention_order", "interim_intervention_order_in_place"),
            ("interim_intervention_order_in_place", "respondent_may_be_excluded_from_home"),
        ],
        "source": "Intervention Orders (Prevention of Abuse) Act 2009 (SA) s.21, s.18(1)(a)",
    },
    {
        "scenario_id": "fv_003",
        "area": "family_violence_sa",
        "jurisdiction": "SA",
        "description": "Respondent contacts the protected person despite IVO being in place.",
        "facts": ["respondent_breaches_intervention_order"],
        "expected_outcome": "criminal_offence_committed",
        "causal_edges": [("respondent_breaches_intervention_order", "criminal_offence_committed")],
        "source": "Intervention Orders (Prevention of Abuse) Act 2009 (SA) s.31",
    },
    {
        "scenario_id": "fv_004",
        "area": "family_violence_sa",
        "jurisdiction": "SA",
        "description": "Tenant holds IVO against co-tenant and wants to leave the lease early.",
        "facts": ["intervention_order_held_by_tenant"],
        "expected_outcome": "tenant_can_terminate_immediately",
        "causal_edges": [("intervention_order_held_by_tenant", "tenant_can_terminate_immediately")],
        "source": "Residential Tenancies Act 1995 (SA) s.83A",
        "as_of": "2022-01-01",
    },
    {
        "scenario_id": "fv_005",
        "area": "family_violence_sa",
        "jurisdiction": "SA",
        "description": "IVO is in place — can the respondent be excluded from the shared home?",
        "facts": ["interim_intervention_order_in_place"],
        "expected_outcome": "respondent_may_be_excluded_from_home",
        "causal_edges": [("interim_intervention_order_in_place", "respondent_may_be_excluded_from_home")],
        "source": "Intervention Orders (Prevention of Abuse) Act 2009 (SA) s.18(1)(a)",
    },
]

SCENARIOS_CONSUMER = [
    {
        "scenario_id": "consumer_001",
        "area": "consumer_protection_federal",
        "jurisdiction": "federal",
        "description": "Phone bought for personal use stops working after 2 months — not repairable.",
        "facts": ["goods_not_of_acceptable_quality", "purchase_for_personal_use", "consumer_guarantee_major_failure"],
        "expected_outcome": "consumer_entitled_to_refund",
        "causal_edges": [
            ("goods_not_of_acceptable_quality", "consumer_guarantee_breached"),
            ("consumer_guarantee_breached", "consumer_entitled_to_remedy"),
            ("consumer_guarantee_major_failure", "consumer_entitled_to_refund"),
        ],
        "source": "Australian Consumer Law s.54, s.259(3)",
    },
    {
        "scenario_id": "consumer_002",
        "area": "consumer_protection_federal",
        "jurisdiction": "federal",
        "description": "Product bought for personal use was not fit for the disclosed purpose.",
        "facts": ["goods_not_fit_for_disclosed_purpose", "purchase_for_personal_use"],
        "expected_outcome": "consumer_entitled_to_remedy",
        "causal_edges": [
            ("goods_not_fit_for_disclosed_purpose", "consumer_guarantee_breached"),
            ("consumer_guarantee_breached", "consumer_entitled_to_remedy"),
        ],
        "source": "Australian Consumer Law s.55, s.259",
    },
    {
        "scenario_id": "consumer_003",
        "area": "consumer_protection_federal",
        "jurisdiction": "federal",
        "description": "Retailer says warranty is void because product was 'used'. Consumer guarantees are statutory.",
        "facts": ["trader_attempts_to_exclude_consumer_guarantee"],
        "expected_outcome": "exclusion_clause_void",
        "causal_edges": [("trader_attempts_to_exclude_consumer_guarantee", "exclusion_clause_void")],
        "source": "Australian Consumer Law s.64",
    },
    {
        "scenario_id": "consumer_004",
        "area": "consumer_protection_federal",
        "jurisdiction": "federal",
        "description": "Trader advertises product as 'new' when it is clearly refurbished.",
        "facts": ["trader_engages_in_misleading_conduct"],
        "expected_outcome": "acl_breach",
        "causal_edges": [("trader_engages_in_misleading_conduct", "acl_breach")],
        "source": "Australian Consumer Law s.18",
    },
]

SCENARIOS_EMPLOYMENT_RIGHTS = [
    {
        "scenario_id": "employ_001",
        "area": "employment_rights_federal",
        "jurisdiction": "federal",
        "description": "Employer has been underpaying casual worker below award rate for 2 years.",
        "facts": ["employer_underpays_wages"],
        "expected_outcome": "underpayment_claim_eligible",
        "causal_edges": [("employer_underpays_wages", "underpayment_claim_eligible")],
        "source": "Fair Work Act 2009 (Cth) s.323",
    },
    {
        "scenario_id": "employ_002",
        "area": "employment_rights_federal",
        "jurisdiction": "federal",
        "description": "Worker discovers they were underpaid 8 years ago. Can they still claim?",
        "facts": ["underpayment_occurred_more_than_6_years_ago"],
        "expected_outcome": "underpayment_claim_out_of_time",
        "causal_edges": [("underpayment_occurred_more_than_6_years_ago", "underpayment_claim_out_of_time")],
        "source": "Fair Work Act 2009 (Cth) s.544",
    },
    {
        "scenario_id": "employ_003",
        "area": "employment_rights_federal",
        "jurisdiction": "federal",
        "description": "Employee terminated — final pay does not include accrued annual leave.",
        "facts": ["accrued_annual_leave_not_paid_on_termination"],
        "expected_outcome": "unpaid_leave_entitlement_owed",
        "causal_edges": [("accrued_annual_leave_not_paid_on_termination", "unpaid_leave_entitlement_owed")],
        "source": "Fair Work Act 2009 (Cth) s.90(2)",
    },
    {
        "scenario_id": "employ_004",
        "area": "employment_rights_federal",
        "jurisdiction": "federal",
        "description": "Employee dismissed for complaining about unpaid overtime — adverse action.",
        "facts": ["employer_takes_adverse_action_for_exercising_workplace_right"],
        "expected_outcome": "general_protections_claim_eligible",
        "causal_edges": [("employer_takes_adverse_action_for_exercising_workplace_right", "general_protections_claim_eligible")],
        "source": "Fair Work Act 2009 (Cth) s.340",
    },
]

SCENARIOS_DEBT = [
    {
        "scenario_id": "debt_001",
        "area": "debt_hardship_federal",
        "jurisdiction": "federal",
        "description": "Person lost job and can no longer meet mortgage repayments — can they ask for relief?",
        "facts": ["borrower_experiencing_financial_hardship"],
        "expected_outcome": "hardship_notice_right_exists",
        "causal_edges": [("borrower_experiencing_financial_hardship", "hardship_notice_right_exists")],
        "source": "National Credit Code (NCCP Act 2009 Cth) s.72",
    },
    {
        "scenario_id": "debt_002",
        "area": "debt_hardship_federal",
        "jurisdiction": "federal",
        "description": "Bank did not respond to hardship notice within 21 days.",
        "facts": ["lender_fails_to_respond_to_hardship_notice"],
        "expected_outcome": "borrower_can_apply_to_tribunal",
        "causal_edges": [("lender_fails_to_respond_to_hardship_notice", "borrower_can_apply_to_tribunal")],
        "source": "National Credit Code s.74",
    },
    {
        "scenario_id": "debt_003",
        "area": "debt_hardship_sa",
        "jurisdiction": "SA",
        "description": "Debt collector is pursuing a debt that is 8 years old.",
        "facts": ["debt_older_than_6_years"],
        "expected_outcome": "debt_statute_barred",
        "causal_edges": [("debt_older_than_6_years", "debt_statute_barred")],
        "source": "Limitation of Actions Act 1936 (SA) s.35",
    },
    {
        "scenario_id": "debt_004",
        "area": "debt_hardship_federal",
        "jurisdiction": "federal",
        "description": "Debt collector calls at midnight and threatens legal action that cannot be taken.",
        "facts": ["debt_collector_uses_harassment_or_coercion"],
        "expected_outcome": "acl_breach",
        "causal_edges": [("debt_collector_uses_harassment_or_coercion", "acl_breach")],
        "source": "Australian Consumer Law s.50; ASIC debt collection guidelines",
    },
    {
        "scenario_id": "debt_005",
        "area": "debt_hardship_federal",
        "jurisdiction": "federal",
        "description": "Person owes $12,000 and cannot pay. Can a creditor force them into bankruptcy?",
        "facts": ["debt_exceeds_bankruptcy_threshold"],
        "expected_outcome": "creditor_may_petition_for_bankruptcy",
        "causal_edges": [("debt_exceeds_bankruptcy_threshold", "creditor_may_petition_for_bankruptcy")],
        "source": "Bankruptcy Act 1966 (Cth) s.44",
    },
    {
        "scenario_id": "debt_006",
        "area": "debt_hardship_federal",
        "jurisdiction": "federal",
        "description": "Person owes child support arrears and is considering bankruptcy.",
        "facts": ["debt_is_child_support_or_court_fine"],
        "expected_outcome": "debt_not_discharged_by_bankruptcy",
        "causal_edges": [("debt_is_child_support_or_court_fine", "debt_not_discharged_by_bankruptcy")],
        "source": "Bankruptcy Act 1966 (Cth) s.153B",
    },
]

ALL_SCENARIOS = (
    SCENARIOS_SA_TENANCY
    + SCENARIOS_LEGAL_AID_SA
    + SCENARIOS_UNFAIR_DISMISSAL
    + SCENARIOS_FAMILY_VIOLENCE
    + SCENARIOS_CONSUMER
    + SCENARIOS_EMPLOYMENT_RIGHTS
    + SCENARIOS_DEBT
)


class LegalEnvironment:
    """Statute-based oracle environment for legal causal reasoning.

    The environment:
      1. Presents a structured fact pattern (scenario) to the agent.
      2. Accepts the agent's predicted outcome.
      3. Applies the statute oracle to determine the actual outcome.
      4. Returns a LegalObservation with correct/incorrect signal.

    The oracle never guesses — all outcomes are determined by encoded statute rules.
    """

    def __init__(self, shuffle: bool = True):
        self.scenarios = list(ALL_SCENARIOS)
        if shuffle:
            random.shuffle(self.scenarios)
        self.current_index = 0
        self.trial_results: List[Tuple[str, bool]] = []

    def get_current_scenario(self) -> Dict[str, Any]:
        idx = self.current_index % len(self.scenarios)
        return self.scenarios[idx]

    def get_state(self) -> Dict[str, Any]:
        scenario = self.get_current_scenario()
        return {
            "scenario_id": scenario["scenario_id"],
            "area": scenario["area"],
            "jurisdiction": scenario["jurisdiction"],
            "description": scenario["description"],
            "facts": scenario["facts"],
            "as_of": scenario.get("as_of"),
        }

    def advance_scenario(self) -> None:
        self.current_index += 1

    def step(self, predicted_outcome: str) -> LegalObservation:
        """Evaluate a predicted outcome against the statute oracle.

        Args:
            predicted_outcome: The agent's predicted legal outcome string.

        Returns:
            LegalObservation with oracle ground truth and correctness signal.
        """
        scenario = self.get_current_scenario()
        actual_outcome = scenario["expected_outcome"]
        correct = predicted_outcome.strip().lower() == actual_outcome.strip().lower()

        self.trial_results.append((scenario["scenario_id"], correct))

        return LegalObservation(
            scenario_id=scenario["scenario_id"],
            area=scenario["area"],
            facts_presented=scenario["facts"],
            predicted_outcome=predicted_outcome,
            actual_outcome=actual_outcome,
            outcome_correct=correct,
            causal_edges=scenario.get("causal_edges", []),
            source_statute=scenario["source"],
            jurisdiction=scenario["jurisdiction"],
            confidence_hint=0.9 if correct else 0.1,
        )

    def accuracy(self) -> float:
        if not self.trial_results:
            return 0.0
        return sum(1 for _, c in self.trial_results if c) / len(self.trial_results)

    def accuracy_by_area(self) -> Dict[str, float]:
        by_area: Dict[str, List[bool]] = {}
        for scenario in self.scenarios:
            sid = scenario["scenario_id"]
            for rsid, correct in self.trial_results:
                if rsid == sid:
                    by_area.setdefault(scenario["area"], []).append(correct)
        return {
            area: sum(results) / len(results)
            for area, results in by_area.items()
            if results
        }
