"""Graph-traversal legal reasoning agent.

The agent does not store legal knowledge in weights. It:
  1. Takes a fact pattern (structured facts from the scenario).
  2. Traverses the causal graph from each fact.
  3. Returns the predicted legal outcome.

No LLM reasoning about law happens here — all reasoning is graph traversal.
The LLM (Qwen, optional) is only used for plain-language fact extraction in query.py.
"""

import random
from datetime import date
from typing import Any, Dict, List, Optional

from causal_graph import LegalCausalGraph


class LegalAgent:
    """Graph-traversal agent for legal causal reasoning.

    Uses epsilon-greedy: epsilon% random exploration (guesses an outcome),
    (1-epsilon)% graph traversal exploitation.
    """

    KNOWN_OUTCOMES = [
        "notice_invalid",
        "notice_valid",
        "rent_increase_invalid",
        "bond_amount_invalid",
        "landlord_in_breach",
        "landlord_entry_unlawful",
        "tenant_entitled_to_compensation",
        "tenancy_becomes_periodic",
        "tenant_can_terminate_immediately",
        "legal_aid_eligible",
        "legal_aid_denied",
        "unfair_dismissal_claim_ineligible",
        "unfair_dismissal_claim_out_of_time",
        "dismissal_procedurally_unfair",
        "general_protections_claim_eligible",
    ]

    def __init__(self, causal_graph: LegalCausalGraph, epsilon: float = 0.15):
        self.cg = causal_graph
        self.epsilon = epsilon

    def predict_outcome(self, state: Dict[str, Any]) -> str:
        """Predict a legal outcome from the fact pattern in state.

        Uses epsilon-greedy:
          - epsilon% random guess from known outcomes (exploration)
          - (1-epsilon)% graph traversal from presented facts (exploitation)

        Returns the most confident outcome string, or 'outcome_unknown'.
        """
        if random.random() < self.epsilon:
            return random.choice(self.KNOWN_OUTCOMES)

        facts = state.get("facts", [])
        jurisdiction = state.get("jurisdiction", "SA")
        as_of = state.get("as_of") or date.today().isoformat()

        result = self.cg.traverse_causal_chain(
            facts=facts,
            jurisdiction=jurisdiction,
            as_of=as_of,
            min_confidence=0.25,
        )

        if result["outcomes"]:
            # Return the outcome with the best path (first reached = shortest chain)
            return result["outcomes"][0]

        # Fallback: check each fact individually for any high-confidence edge
        best_outcome = None
        best_conf = 0.0
        for fact in facts:
            edges = self.cg.get_edges_for_fact(fact, jurisdiction, as_of)
            for edge in edges:
                if edge["confidence"] > best_conf:
                    best_conf = edge["confidence"]
                    best_outcome = edge["effect"]

        return best_outcome if best_outcome else "outcome_unknown"

    def get_causal_explanation(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Return full causal path for an outcome prediction.

        This is the auditable output — every step cites a statute.
        """
        facts = state.get("facts", [])
        jurisdiction = state.get("jurisdiction", "SA")
        as_of = state.get("as_of") or date.today().isoformat()

        return self.cg.traverse_causal_chain(
            facts=facts,
            jurisdiction=jurisdiction,
            as_of=as_of,
            min_confidence=0.25,
        )

    def detect_legal_patterns(self, facts: List[str]) -> List[str]:
        """Identify which known legal fact categories are present.

        Used by the feedback loop to map observations to graph nodes.
        """
        patterns = []
        notice_facts = {
            "notice_not_in_writing", "notice_in_writing",
            "notice_period_less_than_90_days", "notice_period_at_least_90_days",
            "notice_period_less_than_60_days", "notice_period_at_least_60_days",
        }
        rent_facts = {
            "rent_increased_within_12_months",
            "rent_increase_notice_less_than_28_days",
            "rent_increase_notice_less_than_60_days",
        }
        bond_facts = {"bond_exceeds_4_weeks_rent", "bond_not_lodged_with_cbs"}
        entry_facts = {"entry_without_24_hours_notice", "more_than_4_inspections_per_year"}
        aid_facts = {
            "income_below_legal_aid_threshold", "income_above_legal_aid_threshold",
            "assets_below_legal_aid_threshold",
            "matter_is_tenancy_dispute", "matter_is_criminal_charge",
            "matter_is_commercial_dispute",
        }
        dismissal_facts = {
            "employed_less_than_6_months", "employed_less_than_12_months",
            "application_filed_after_21_days", "dismissal_is_genuine_redundancy",
            "employer_fails_to_follow_dismissal_procedure",
            "employer_fails_to_pay_entitlements_on_termination",
        }

        fact_set = set(facts)
        if fact_set & notice_facts:
            patterns.append("notice_dispute")
        if fact_set & rent_facts:
            patterns.append("rent_increase_dispute")
        if fact_set & bond_facts:
            patterns.append("bond_dispute")
        if fact_set & entry_facts:
            patterns.append("unlawful_entry_dispute")
        if fact_set & aid_facts:
            patterns.append("legal_aid_application")
        if fact_set & dismissal_facts:
            patterns.append("employment_dispute")

        return patterns if patterns else ["general_legal_matter"]
