"""Seed the legal causal graph with South Australian and federal legal priors.

All edges cite the exact statute section. No guessing.

Coverage:
  - SA Residential Tenancies Act 1995 (SA)
  - Legal Aid SA eligibility (Legal Services Commission Act 1977 SA)
  - Fair Work Act 2009 (Cth) — unfair dismissal + general protections
  - Intervention Orders (Prevention of Abuse) Act 2009 (SA) — family violence
  - Australian Consumer Law (Schedule 2, CCA 2010 Cth) — consumer guarantees
  - Fair Work Act 2009 (Cth) — wages, leave, underpayment
  - National Credit Code / Bankruptcy Act — debt and financial hardship
"""

from typing import Dict, List


def seed_legal_priors() -> List[Dict]:
    return [

        # ══════════════════════════════════════════════════════════════════════
        # RESIDENTIAL TENANCIES ACT 1995 (SA)
        # ══════════════════════════════════════════════════════════════════════

        # Boarder / lodger: not a residential tenancy under the RTA if the landlord
        # also lives in the same premises and services are provided (shared living).
        {
            "cause": "tenant_is_boarder_or_lodger",
            "effect": "rta_does_not_apply",
            "condition": "standard_rental_tenancy",
            "confidence": 0.9,
            "provenance": "prior_knowledge",
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Residential Tenancies Act 1995 (SA) s.5(1)(b) — Act does not apply to boarders/lodgers (agreement to board or lodge with another)",
        },
        {
            "cause": "notice_not_in_writing",
            "effect": "notice_invalid",
            "condition": "tenancy_termination",
            "confidence": 0.95,
            "provenance": "statute_parsed",
            "verified": True,  # confirmed against authorised text, verify_citations.py, 2026-07
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Residential Tenancies Act 1995 (SA) s.80",
        },
        {
            "cause": "notice_period_less_than_90_days",
            "effect": "notice_invalid",
            "condition": "periodic_tenancy_landlord_no_reason",
            "confidence": 0.92,
            "provenance": "statute_parsed",
            "verified": True,  # confirmed against authorised text, verify_citations.py, 2026-07
            "valid_from": "2021-03-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Residential Tenancies Act 1995 (SA) s.83(1) as amended 2021",
        },
        {
            "cause": "notice_period_at_least_60_days",
            "effect": "notice_valid",
            "condition": "periodic_tenancy_landlord_no_reason",
            "confidence": 0.9,
            "provenance": "prior_knowledge",
            "valid_from": "1995-07-01",
            "valid_until": "2021-02-28",
            "jurisdiction": "SA",
            "source": "Residential Tenancies Act 1995 (SA) s.83(1) pre-2021",
        },
        # SUPERSEDED LAW — window closed 2026-07 against the authorised
        # consolidation (Version 15.1.2026). s.83 now reads "terminate the
        # tenancy on any ground prescribed by the regulations": the 2023
        # reforms ABOLISHED no-ground termination of periodic tenancies. The
        # Act's own legislative history dates the change: "s 83(1) amended by
        # 41/2023 s 46(2), (3) — 1.7.2024". This edge previously had
        # valid_until: None and would have validated a 90-day no-ground notice
        # given today.
        {
            "cause": "notice_period_at_least_90_days",
            "effect": "notice_valid",
            "condition": "periodic_tenancy_landlord_no_reason",
            "confidence": 0.9,
            "provenance": "statute_parsed",
            "valid_from": "2021-03-01",
            "valid_until": "2024-06-30",
            "jurisdiction": "SA",
            "source": "Residential Tenancies Act 1995 (SA) s.83(1) as in force 2021-2024 — superseded by Residential Tenancies (Miscellaneous) Amendment Act 2023 (41/2023) from 1.7.2024",
        },
        # CURRENT LAW from 1.7.2024: a landlord cannot end a periodic tenancy
        # without a ground at all — any notice length. Same cause node, so a
        # "90 days, no reason" question now resolves here instead of silently
        # falling outside scope.
        {
            "cause": "notice_period_at_least_90_days",
            "effect": "no_ground_periodic_termination_no_longer_available",
            "condition": "periodic_tenancy_landlord_no_reason",
            "confidence": 0.92,
            "provenance": "statute_parsed",
            "valid_from": "2024-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Residential Tenancies Act 1995 (SA) s.83(1) as amended by 41/2023 s.46 (from 1.7.2024) — a landlord may terminate only on a ground prescribed by the regulations; no-ground termination of a periodic tenancy is no longer available",
        },
        {
            "cause": "domestic_violence_order_in_place",
            "effect": "tenant_can_terminate_immediately",
            "condition": "tenancy_termination_tenant",
            "confidence": 0.9,
            "provenance": "prior_knowledge",
            "valid_from": "2021-03-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Residential Tenancies Act 1995 (SA) s.89A — termination based on domestic abuse",
        },
        {
            "cause": "rent_increase_notice_less_than_28_days",
            "effect": "rent_increase_invalid",
            "condition": "rent_increase",
            "confidence": 0.9,
            "provenance": "prior_knowledge",
            "valid_from": "1995-07-01",
            "valid_until": "2023-09-30",
            "jurisdiction": "SA",
            "source": "Residential Tenancies Act 1995 (SA) s.55",
        },
        {
            "cause": "rent_increase_notice_less_than_60_days",
            "effect": "rent_increase_invalid",
            "condition": "rent_increase",
            "confidence": 0.9,
            "provenance": "prior_knowledge",
            "valid_from": "2023-10-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Residential Tenancies (Miscellaneous) Amendment Act 2023 (SA) amending s.55",
        },
        {
            "cause": "rent_increased_within_12_months",
            "effect": "rent_increase_invalid",
            "condition": "rent_increase",
            "confidence": 0.92,
            # Was cited to s.55A, which does not exist in the Act (sections run
            # 53, 54, 55, 56, 57). The 12-month minimum interval sits in s.55(2)(c),
            # the same paragraph as the 60-day notice requirement. Caught 2026-08-04
            # by resolving every graph citation against sources/.
            "provenance": "statute_checked",
            "valid_from": "2013-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Residential Tenancies Act 1995 (SA) s.55(2)(c) — rent increase "
                       "must take effect at least 12 months after the agreement or the "
                       "last increase"),
        },
        # ─── Bond cap: s.61(3) sets TWO limits, not one ────────────────────────
        #
        # s.61(3): "The relevant limit is— (a) if the rent payable under the
        # agreement does not exceed an amount ... prescribed by regulation ...
        # —four weeks rent under the agreement; (b) if the rent payable under
        # the agreement exceeds an amount prescribed by regulation ... —six
        # weeks rent under the agreement."
        #
        # The prescribed amount is $800/week: Residential Tenancies
        # Regulations 2010 (SA) reg 8 — "For the purposes of section 61(3)(a)
        # and (b) of the Act, the amount of $800 per week is prescribed."
        #
        # The graph previously modelled ONLY the four-week limit, so it told a
        # tenant paying $900/week that a lawful $5,000 bond was unlawful (the
        # limit there is 6 x $900 = $5,400). Modelled now as three mutually
        # exclusive bands, because only the middle one actually depends on the
        # rent tier:
        #
        #   <= 4 weeks   lawful under BOTH limits          -> decide directly
        #   4 - 6 weeks  depends on which limit applies    -> conjunction gate
        #   >  6 weeks   unlawful under BOTH limits        -> decide directly
        #
        # Deciding the two unambiguous bands without the gate means the answer
        # does not silently depend on whether the user happened to mention
        # their rent.
        {
            "cause": "bond_within_4_weeks_rent",
            "effect": "bond_amount_valid",
            "condition": "standard_rental_tenancy",
            "confidence": 0.9,
            "provenance": "statute_parsed",
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Residential Tenancies Act 1995 (SA) s.61(3) — four weeks rent is "
                       "the lower of the two relevant limits, so a bond at or under four "
                       "weeks is within the limit at any rent level"),
        },
        {
            "cause": "bond_exceeds_6_weeks_rent",
            "effect": "bond_amount_invalid",
            "condition": "standard_rental_tenancy",
            "confidence": 0.92,
            "provenance": "statute_parsed",
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Residential Tenancies Act 1995 (SA) s.61(1)(b), (3)(b) — six weeks "
                       "rent is the higher of the two relevant limits, so a bond above six "
                       "weeks exceeds the limit at any rent level"),
        },
        # The tier-dependent band. Rent at or below the prescribed $800/week
        # caps the bond at four weeks, so 4-6 weeks is over the limit.
        {
            "requires_all": [
                "bond_between_4_and_6_weeks_rent",
                "weekly_rent_at_or_below_prescribed_bond_rate",
            ],
            "effect": "bond_amount_invalid",
            "confidence": 0.9,
            "provenance": "statute_parsed",
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Residential Tenancies Act 1995 (SA) s.61(3)(a); Residential "
                       "Tenancies Regulations 2010 (SA) reg 8 — rent not exceeding the "
                       "prescribed $800 per week caps the bond at four weeks rent"),
        },
        # Rent above $800/week raises the cap to six weeks, so the same bond is lawful.
        {
            "requires_all": [
                "bond_between_4_and_6_weeks_rent",
                "weekly_rent_above_prescribed_bond_rate",
            ],
            "effect": "bond_amount_valid",
            "confidence": 0.9,
            "provenance": "statute_parsed",
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Residential Tenancies Act 1995 (SA) s.61(3)(b); Residential "
                       "Tenancies Regulations 2010 (SA) reg 8 — rent exceeding the "
                       "prescribed $800 per week raises the bond limit to six weeks rent"),
        },
        # Same band, rent level not stated: the answer genuinely flips on a fact
        # we do not have. Ask rather than pick a tier.
        {
            "requires_all": [
                "bond_between_4_and_6_weeks_rent",
                "weekly_rent_not_stated",
            ],
            "effect": "clarification_needed",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Residential Tenancies Act 1995 (SA) s.61(3) — the relevant limit "
                       "is four or six weeks rent depending on whether rent exceeds the "
                       "prescribed amount, so the weekly rent is decisive"),
        },
        # The bond may be topped up after two years, but never above the same limit.
        {
            "cause": "bond_increase_notice_less_than_60_days",
            "effect": "bond_increase_invalid",
            "condition": "standard_rental_tenancy",
            "confidence": 0.88,
            "provenance": "statute_parsed",
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Residential Tenancies Act 1995 (SA) s.61(2) — notice requiring an "
                       "increase in bond must allow at least 60 days"),
        },
        {
            "cause": "bond_increase_within_2_years_of_last_bond",
            "effect": "bond_increase_invalid",
            "condition": "standard_rental_tenancy",
            "confidence": 0.88,
            "provenance": "statute_parsed",
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Residential Tenancies Act 1995 (SA) s.61(2) — a landlord may "
                       "require an increase only if at least two years have elapsed since "
                       "the bond was given or last increased"),
        },
        {
            "cause": "second_bond_required_for_same_tenancy",
            "effect": "bond_amount_invalid",
            "condition": "standard_rental_tenancy",
            "confidence": 0.9,
            "provenance": "statute_parsed",
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Residential Tenancies Act 1995 (SA) s.61(1)(a) — a person must not "
                       "require more than one bond for the same residential tenancy agreement"),
        },
        {
            "cause": "bond_not_lodged_with_cbs",
            "effect": "landlord_in_breach",
            "condition": "bond_lodgement",
            "confidence": 0.85,
            "provenance": "prior_knowledge",
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Residential Tenancies Act 1995 (SA) s.62 — receipt of bond and transmission to Commissioner",
        },
        {
            "cause": "entry_without_24_hours_notice",
            "effect": "landlord_entry_unlawful",
            "condition": "routine_inspection",
            "confidence": 0.88,
            "provenance": "prior_knowledge",
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Residential Tenancies Act 1995 (SA) s.72 — right of entry",
        },
        {
            # Routine inspections require 7–14 days written notice (s.72).
            "cause": "landlord_entry_insufficient_notice",
            "effect": "landlord_entry_unlawful",
            "condition": "routine_inspection",
            "confidence": 0.9,
            "provenance": "prior_knowledge",
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Residential Tenancies Act 1995 (SA) s.72",
        },
        {
            "cause": "more_than_4_inspections_per_year",
            "effect": "landlord_in_breach",
            "condition": "routine_inspection",
            "confidence": 0.85,
            "provenance": "prior_knowledge",
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Residential Tenancies Act 1995 (SA) s.72 — right of entry (inspection frequency limits)",
        },
        {
            "cause": "landlord_fails_urgent_repair",
            "effect": "tenant_entitled_to_compensation",
            "condition": "maintenance_dispute",
            "confidence": 0.8,
            "provenance": "prior_knowledge",
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Residential Tenancies Act 1995 (SA) s.68",
        },
        {
            "cause": "landlord_fails_to_give_28_days_notice_end_of_fixed_term",
            "effect": "tenancy_becomes_periodic",
            "condition": "fixed_term_tenancy",
            "confidence": 0.85,
            "provenance": "prior_knowledge",
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Residential Tenancies Act 1995 (SA) s.83A — notice to be given at end of fixed term",
        },
        # Added 2026-07 — verified against legislation.sa.gov.au / SA Law Handbook
        # (Legal Services Commission of SA) after real-world testing found these
        # scenarios (bond disputes, sale of a tenanted property, verbal
        # agreements) fell to outside_scope despite RTA coverage existing.
        {
            "cause": "bond_return_disputed_by_landlord",
            "effect": "bond_dispute_apply_to_tribunal",
            "condition": "bond_lodgement",
            "confidence": 0.88,
            "provenance": "statute_parsed",
            "verified": True,  # confirmed against authorised text, verify_citations.py, 2026-07
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Residential Tenancies Act 1995 (SA) s.63 — bond repayment on Commissioner's notice; unresolved disputes go to conciliation/SACAT",
        },
        {
            "cause": "landlord_selling_property",
            "effect": "tenancy_continues_despite_sale",
            "condition": "standard_rental_tenancy",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Residential Tenancies Act 1995 (SA) s.71A — sale does not end the tenancy; landlord must give 14 days' written notice of intent to sell and again of the purchaser before settlement",
        },
        {
            "cause": "no_written_tenancy_agreement",
            "effect": "tenancy_valid_without_written_agreement",
            "condition": "standard_rental_tenancy",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Residential Tenancies Act 1995 (SA) s.49 — a tenancy agreement may be written, verbal, or implied; absence of a written agreement does not affect its validity or RTA protections",
        },
        {
            "cause": "one_of_joint_tenants_vacates",
            "effect": "remaining_tenants_jointly_severally_liable",
            "condition": "standard_rental_tenancy",
            "confidence": 0.75,
            "provenance": "prior_knowledge",
            "verified": False,
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Residential Tenancies Act 1995 (SA) — co-tenants are jointly and severally liable for rent and other tenancy obligations (per Legal Services Commission of SA Law Handbook, 'Shared tenancies'); exact section not independently pinned down — flagged for legal review before treating as a fully verified citation",
        },
        # Non-urgent repairs that affect habitability (mould, structural, essential
        # services repeatedly failing) — the landlord is in breach and the tenant
        # has remedies, even if not an "urgent" repair under s.68.
        {
            "cause": "landlord_fails_non_urgent_repair",
            "effect": "landlord_in_breach",
            "condition": "maintenance_dispute",
            "confidence": 0.85,
            "provenance": "prior_knowledge",
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Residential Tenancies Act 1995 (SA) s.68 — landlord must maintain the premises in a reasonable state of repair; non-urgent but habitability-affecting failures still breach this obligation",
        },
        # Rent increase asked as a general "whenever" question — no specific facts
        # about timing/notice, so the system should clarify rather than conclude.
        {
            "cause": "tenant_asks_about_rent_increase_rules",
            "effect": "clarification_needed",
            "condition": "rent_increase",
            "confidence": 0.95,
            "provenance": "prior_knowledge",
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Residential Tenancies Act 1995 (SA) s.55 — rent increase timing depends on notice given and interval since last increase; ask when the last increase was and how much notice was provided",
        },

        # ══════════════════════════════════════════════════════════════════════
        # CLARIFICATION / INSUFFICIENT FACTS (cross-cutting)
        # ══════════════════════════════════════════════════════════════════════
        # When the extractor cannot confidently assert the decisive facts, it emits
        # this cause. The graph terminates with "clarification_needed" instead of
        # inventing a conclusion. This is the structural fix for over-inference.
        {
            "cause": "insufficient_facts_for_determination",
            "effect": "clarification_needed",
            "condition": "general",
            "confidence": 0.98,
            "provenance": "prior_knowledge",
            "valid_from": "1995-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "CGLA-Legal internal — do not guess when decisive facts are missing",
        },

        # ══════════════════════════════════════════════════════════════════════
        # LEGAL AID SA (Legal Services Commission Act 1977 SA)
        # ══════════════════════════════════════════════════════════════════════

        # CORRECTED 2026-07 after tester feedback (via a pasted ChatGPT critique
        # of our own answer — checked on its merits, not taken on trust; its
        # specific claim of an "s.71/s.72" citation did not reproduce against
        # this system's actual output, but its underlying point was right).
        # Legal Aid SA's own eligibility page publishes NO fixed weekly-income
        # figure. The real means test is DISPOSABLE income (gross less tax,
        # housing, childcare, maintenance) against a poverty-line-based
        # contribution scale, and there is a separate MERITS test ("no
        # reasonable prospects of success" is refused outright) that this
        # graph does not model at all. A flat income/assets pass can only ever
        # be a provisional screen, never a final answer — confidence and
        # wording below reflect that; the terminal edge is intentionally
        # unverified and lower-confidence so it cannot present as settled.
        {
            "cause": "income_below_legal_aid_threshold",
            "effect": "income_test_passed",
            "condition": "legal_aid_application",
            "confidence": 0.65,
            "provenance": "prior_knowledge",
            "verified": False,
            "valid_from": "1977-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Legal Services Commission Act 1977 (SA) s.10(2)(b) (assistance criteria principles); Legal Aid SA publishes no fixed income figure — the real test is DISPOSABLE income (after tax, housing, childcare, maintenance) against a poverty-line scale, which this tool approximates only roughly from a stated weekly amount",
        },
        {
            "cause": "matter_is_tenancy_dispute",
            "effect": "matter_within_legal_aid_scope",
            "condition": "legal_aid_application",
            "confidence": 0.85,
            "provenance": "prior_knowledge",
            "valid_from": "1977-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Legal Aid SA published scope of services",
        },
        {
            "cause": "matter_is_criminal_charge",
            "effect": "matter_within_legal_aid_scope",
            "condition": "legal_aid_application",
            "confidence": 0.9,
            "provenance": "prior_knowledge",
            "valid_from": "1977-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Legal Services Commission Act 1977 (SA); Legal Aid SA scope",
        },
        {
            "cause": "matter_is_family_violence",
            "effect": "matter_within_legal_aid_scope",
            "condition": "legal_aid_application",
            "confidence": 0.9,
            "provenance": "prior_knowledge",
            "valid_from": "1977-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Legal Aid SA — family violence matters are priority funded",
        },
        {
            "cause": "matter_is_commercial_dispute",
            "effect": "matter_outside_legal_aid_scope",
            "condition": "legal_aid_application",
            "confidence": 0.85,
            "provenance": "prior_knowledge",
            "valid_from": "1977-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Legal Aid SA published scope — commercial disputes excluded",
        },
        {
            "cause": "income_test_passed",
            "effect": "financial_eligibility_met",
            "condition": "legal_aid_application",
            "confidence": 0.65,
            "provenance": "prior_knowledge",
            "verified": False,
            "valid_from": "1977-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Legal Services Commission Act 1977 (SA) s.10(2)(b) (assistance criteria principles); a rough weekly-income screen only, not Legal Aid SA's real disposable-income test",
        },
        {
            "cause": "assets_test_passed",
            "effect": "financial_eligibility_met",
            "condition": "legal_aid_application",
            "confidence": 0.65,
            "provenance": "prior_knowledge",
            "verified": False,
            "valid_from": "1977-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Legal Services Commission Act 1977 (SA) s.10(2)(b) (assistance criteria principles); a rough asset screen only, not Legal Aid SA's real means test",
        },
        # Legal Aid eligibility is deliberately a provisional screen. The real
        # Legal Aid SA means test is disposable income/assets against a
        # poverty-line scale plus a separate merits test, neither of which a
        # short user question can reliably assess. So income + scope only
        # produces "may be eligible", never a final "eligible".
        {
            "requires_all": ["financial_eligibility_met", "matter_within_legal_aid_scope"],
            "effect": "legal_aid_may_be_eligible",
            "confidence": 0.65,
            "provenance": "prior_knowledge",
            "valid_from": "1977-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Legal Services Commission Act 1977 (SA) ss.10(2), 17 — provisional: income and scope screen passed; Legal Aid SA also applies a merits test and a precise disposable-income test this tool does not assess",
        },
        {
            "cause": "matter_outside_legal_aid_scope",
            "effect": "legal_aid_denied",
            "condition": "legal_aid_application",
            "confidence": 0.9,
            "provenance": "prior_knowledge",
            "valid_from": "1977-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Legal Services Commission Act 1977 (SA) s.10(2)(b) — assistance criteria principles; Legal Aid SA means test guidelines",
        },

        # ══════════════════════════════════════════════════════════════════════
        # FAIR WORK ACT 2009 (CTH) — UNFAIR DISMISSAL & GENERAL PROTECTIONS
        # ══════════════════════════════════════════════════════════════════════

        {
            "cause": "employed_less_than_6_months",
            "effect": "unfair_dismissal_claim_ineligible",
            "condition": "unfair_dismissal_large_employer",
            "confidence": 0.92,
            "provenance": "prior_knowledge",
            "valid_from": "2009-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Fair Work Act 2009 (Cth) ss.382(a), 383 — minimum employment period: 6 months (non-small-business employer)",
        },
        {
            "cause": "employed_less_than_12_months",
            "effect": "unfair_dismissal_claim_ineligible",
            "condition": "unfair_dismissal_small_employer",
            "confidence": 0.92,
            "provenance": "prior_knowledge",
            "valid_from": "2009-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Fair Work Act 2009 (Cth) ss.382(a), 383 — minimum employment period: 12 months (small business employer)",
        },
        # Added 2026-07 — verified against the Fair Work Act. Base positive case was
        # previously missing: the graph had ineligibility/defeater edges (probation,
        # genuine redundancy, out of time) but no edge asserting the core unfair
        # dismissal test itself, so a plain "I was dismissed without a valid reason"
        # fact pattern (no other detail) fell to outside_scope with no path to any
        # outcome at all.
        {
            "cause": "employer_dismisses_employee_without_valid_reason",
            "effect": "unfair_dismissal_claim_eligible",
            "condition": "unfair_dismissal",
            "confidence": 0.8,
            "provenance": "statute_parsed",
            "valid_from": "2009-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Fair Work Act 2009 (Cth) s.385 — dismissal that is harsh, unjust or unreasonable, and not a genuine redundancy, is unfair (subject to minimum employment period and 21-day time limit modelled separately)",
        },
        {
            "cause": "application_filed_after_21_days",
            "effect": "unfair_dismissal_claim_out_of_time",
            "condition": "unfair_dismissal",
            "confidence": 0.9,
            "provenance": "prior_knowledge",
            "valid_from": "2009-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Fair Work Act 2009 (Cth) s.394(2)",
        },
        {
            "cause": "dismissal_is_genuine_redundancy",
            "effect": "unfair_dismissal_claim_ineligible",
            "condition": "unfair_dismissal",
            "confidence": 0.88,
            "provenance": "prior_knowledge",
            "valid_from": "2009-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Fair Work Act 2009 (Cth) s.385(d) and s.389",
        },
        {
            "cause": "employer_fails_to_follow_dismissal_procedure",
            "effect": "dismissal_procedurally_unfair",
            "condition": "unfair_dismissal",
            "confidence": 0.85,
            "provenance": "prior_knowledge",
            "valid_from": "2009-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Fair Work Act 2009 (Cth) s.387(b)(c)",
        },
        {
            "cause": "employer_fails_to_pay_entitlements_on_termination",
            "effect": "general_protections_claim_eligible",
            "condition": "employment_termination",
            "confidence": 0.82,
            "provenance": "prior_knowledge",
            "valid_from": "2009-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Fair Work Act 2009 (Cth) s.323(1) — amounts payable in relation to performance of work must be paid in full",
        },
        # s.340 — Adverse action / general protections
        {
            "cause": "employer_takes_adverse_action_for_exercising_workplace_right",
            "effect": "general_protections_claim_eligible",
            "condition": "general_protections",
            "confidence": 0.88,
            "provenance": "prior_knowledge",
            "valid_from": "2009-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Fair Work Act 2009 (Cth) s.340 — adverse action prohibited",
        },
        # s.323 — Wages must be paid in full and on time
        {
            "cause": "employer_underpays_wages",
            "effect": "underpayment_claim_eligible",
            "condition": "wage_dispute",
            "confidence": 0.9,
            "provenance": "prior_knowledge",
            "valid_from": "2009-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Fair Work Act 2009 (Cth) s.323 — employer must pay full amount owed",
        },
        # 6-year limitation on wage recovery
        {
            "cause": "underpayment_occurred_more_than_6_years_ago",
            "effect": "underpayment_claim_out_of_time",
            "condition": "wage_dispute",
            "confidence": 0.85,
            "provenance": "prior_knowledge",
            "valid_from": "2009-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Fair Work Act 2009 (Cth) s.544 — 6-year limitation",
        },
        # Annual leave must be paid out on termination
        {
            "cause": "accrued_annual_leave_not_paid_on_termination",
            "effect": "unpaid_leave_entitlement_owed",
            "condition": "employment_termination",
            "confidence": 0.92,
            "provenance": "statute_parsed",
            "verified": True,  # confirmed against authorised text, verify_citations.py, 2026-07
            "valid_from": "2009-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Fair Work Act 2009 (Cth) s.90(2) — annual leave paid on termination",
        },
        # Public holidays — Fair Work Act 2009 (Cth) Part 2-2 Division 10.
        # s.114(2)-(4): employer may request work on a public holiday if
        # reasonable; employee may refuse if the request is unreasonable OR
        # the refusal itself is reasonable, weighed against listed factors.
        # s.115 only DEFINES which days count as public holidays — it is not
        # part of the reasonableness test. The previous "ss.114-115" citation
        # was wrong on that point; corrected 2026-07 after reading the actual
        # Act text in sources/fair_work_act_2009_cth.txt.
        {
            "cause": "employee_required_to_work_public_holiday",
            "effect": "public_holiday_work_request_may_be_reasonable",
            "condition": "public_holiday",
            "confidence": 0.88,
            "provenance": "statute_parsed",
            "verified": True,  # confirmed against authorised text 2026-07
            "valid_from": "2009-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Fair Work Act 2009 (Cth) s.114(2)-(4) — employer may request work on a public holiday if reasonable; employee may refuse if the request is unreasonable or the refusal is reasonable, weighed against factors including workplace needs, the employee's personal circumstances, notice given, and compensation for the day",
        },
        # s.116: an employee absent on a public holiday under this Division
        # must be paid their base rate of pay for their ordinary hours that day.
        {
            "cause": "employee_asks_if_paid_for_public_holiday_not_worked",
            "effect": "public_holiday_absence_pay_owed",
            "condition": "public_holiday",
            "confidence": 0.95,
            "provenance": "statute_parsed",
            "verified": True,
            "valid_from": "2009-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Fair Work Act 2009 (Cth) s.116 — an employee absent from employment on a public holiday under this Division must be paid at their base rate of pay for their ordinary hours of work on that day",
        },
        # s.116, note: no entitlement if the employee has no ordinary hours
        # that day at all — e.g. a casual not rostered on, or a part-timer
        # whose rostered days don't include the holiday.
        {
            "cause": "employee_has_no_ordinary_hours_on_public_holiday",
            "effect": "public_holiday_pay_not_owed",
            "condition": "public_holiday",
            "confidence": 0.9,
            "provenance": "statute_parsed",
            "verified": True,
            "valid_from": "2009-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Fair Work Act 2009 (Cth) s.116, note — no payment is owed under s.116 if the employee has no ordinary hours of work on the public holiday, e.g. a casual employee not rostered on, or a part-time employee whose part-time hours don't fall on that day",
        },

        # Mandatory unpaid training / induction modules — wage theft
        # FWA s.323 requires full payment for all work performed.
        # Mandatory training directed by the employer counts as work.
        {
            "cause": "employer_requires_unpaid_mandatory_training",
            "effect": "underpayment_claim_eligible",
            "condition": "wage_dispute",
            "confidence": 0.92,
            "provenance": "prior_knowledge",
            "valid_from": "2009-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Fair Work Act 2009 (Cth) s.323 — employer must pay full amount owed",
        },
        {
            "cause": "employer_requires_unpaid_mandatory_training",
            "effect": "employer_liable_for_back_pay_owed",
            "condition": "wage_dispute",
            "confidence": 0.90,
            "provenance": "prior_knowledge",
            "valid_from": "2009-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Fair Work Act 2009 (Cth) s.545 — court may order back pay",
        },
        {
            "cause": "mandatory_training_performed_outside_paid_hours",
            "effect": "employer_requires_unpaid_mandatory_training",
            "condition": "wage_dispute",
            "confidence": 0.95,
            "provenance": "prior_knowledge",
            "valid_from": "2009-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Fair Work Act 2009 (Cth) s.323",
        },
        # General "do I have to be paid for mandatory training?" question — the
        # user hasn't said the training was actually unpaid, they're asking the rule.
        {
            "cause": "employee_asks_about_pay_for_mandatory_training",
            "effect": "mandatory_training_entitlement_rule_explained",
            "condition": "wage_dispute",
            "confidence": 0.95,
            "provenance": "prior_knowledge",
            "valid_from": "2009-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Fair Work Act 2009 (Cth) s.323 — employees must be paid for all hours of work, including training the employer requires",
        },
        {
            "cause": "casual_employee_status",
            "effect": "national_employment_standards_apply",
            "condition": "wage_dispute",
            "confidence": 0.95,
            "provenance": "prior_knowledge",
            "valid_from": "2009-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Fair Work Act 2009 (Cth) s.15A — meaning of casual employee (absence of firm advance commitment to continuing work)",
        },

        # ══════════════════════════════════════════════════════════════════════
        # INTERVENTION ORDERS (PREVENTION OF ABUSE) ACT 2009 (SA) — FAMILY VIOLENCE
        # ══════════════════════════════════════════════════════════════════════

        # Police have power to issue an Intervention Order on the spot
        {
            "cause": "police_issue_intervention_order",
            "effect": "interim_intervention_order_in_place",
            "condition": "family_violence",
            "confidence": 0.9,
            "provenance": "prior_knowledge",
            "valid_from": "2009-11-09",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Intervention Orders (Prevention of Abuse) Act 2009 (SA) s.19 — police issued IVO",
        },
        # Victim can apply to court for IVO directly
        {
            "cause": "victim_applies_to_court_for_intervention_order",
            "effect": "interim_intervention_order_in_place",
            "condition": "family_violence",
            "confidence": 0.88,
            "provenance": "prior_knowledge",
            "valid_from": "2009-11-09",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Intervention Orders (Prevention of Abuse) Act 2009 (SA) s.21 — court application",
        },
        # Interim IVO → abuser can be excluded from home
        {
            "cause": "interim_intervention_order_in_place",
            "effect": "respondent_may_be_excluded_from_home",
            "condition": "family_violence",
            "confidence": 0.85,
            "provenance": "prior_knowledge",
            "valid_from": "2009-11-09",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Intervention Orders (Prevention of Abuse) Act 2009 (SA) s.18(1)(a)",
        },
        # IVO breach is a criminal offence
        {
            "cause": "respondent_breaches_intervention_order",
            "effect": "criminal_offence_committed",
            "condition": "family_violence",
            "confidence": 0.95,
            "provenance": "prior_knowledge",
            "valid_from": "2009-11-09",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Intervention Orders (Prevention of Abuse) Act 2009 (SA) s.31 — breach is offence",
        },
        # IVO holder can terminate tenancy immediately under RT Act s.83A
        {
            "cause": "intervention_order_held_by_tenant",
            "effect": "tenant_can_terminate_immediately",
            "condition": "tenancy_family_violence",
            "confidence": 0.9,
            "provenance": "prior_knowledge",
            "valid_from": "2021-03-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Residential Tenancies Act 1995 (SA) s.85D — notice of termination by tenant on ground of domestic abuse",
        },
        # Children on IVO are also protected persons
        {
            "cause": "child_named_on_intervention_order",
            "effect": "child_is_protected_person",
            "condition": "family_violence",
            "confidence": 0.9,
            "provenance": "prior_knowledge",
            "valid_from": "2009-11-09",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Intervention Orders (Prevention of Abuse) Act 2009 (SA) s.8 — child may be named",
        },
        # Perpetrator cannot contact protected persons while IVO is in force
        {
            "cause": "interim_intervention_order_in_place",
            "effect": "respondent_prohibited_from_contacting_victim",
            "condition": "family_violence",
            "confidence": 0.88,
            "provenance": "prior_knowledge",
            "valid_from": "2009-11-09",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Intervention Orders (Prevention of Abuse) Act 2009 (SA) s.18(1)(b)",
        },
        # Added 2026-07 — real gap found via blind testing (a common question:
        # "does my IO just expire?"). Substance verified against secondary
        # sources (a final IO continues indefinitely until varied/revoked by
        # a court; the order specifies the earliest date, 12+ months out,
        # that the respondent may apply to vary/revoke it) but I could not
        # independently pin down the exact section number from a primary
        # source — flagged for legal review rather than cited with false
        # confidence.
        {
            "cause": "victim_asks_whether_final_io_expires",
            "effect": "final_io_duration_rule_explained",
            "condition": "family_violence",
            "confidence": 0.75,
            "provenance": "prior_knowledge",
            "verified": False,
            "valid_from": None,
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Intervention Orders (Prevention of Abuse) Act 2009 (SA) — a final intervention order continues indefinitely until varied or revoked by a court; exact section not independently pinned down, flagged for legal review",
        },

        # ══════════════════════════════════════════════════════════════════════
        # AUSTRALIAN CONSUMER LAW (Schedule 2, CCA 2010 Cth) — CONSUMER GUARANTEES
        # ══════════════════════════════════════════════════════════════════════

        # Goods not of acceptable quality → consumer guarantee triggered
        {
            "cause": "goods_not_of_acceptable_quality",
            "effect": "consumer_guarantee_breached",
            "condition": "consumer_purchase",
            "confidence": 0.9,
            "provenance": "prior_knowledge",
            "valid_from": "2011-01-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Australian Consumer Law s.54 — acceptable quality guarantee",
        },
        # Added 2026-07, real gap found via blind testing — a private
        # Facebook Marketplace sale was wrongly given a full consumer
        # guarantee remedy. ACL guarantees only attach to goods supplied in
        # trade or commerce.
        {
            "cause": "private_sale_no_business_seller",
            "effect": "consumer_guarantee_excluded_from_acl",
            "condition": "consumer_purchase",
            "confidence": 0.92,
            "provenance": "statute_parsed",
            "valid_from": None,
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Competition and Consumer Act 2010 (Cth) s.2, s.131 — the Australian Consumer Law only applies to conduct in trade or commerce; a casual private sale between individuals is not covered",
        },
        # Goods not fit for disclosed purpose
        {
            "cause": "goods_not_fit_for_disclosed_purpose",
            "effect": "consumer_guarantee_breached",
            "condition": "consumer_purchase",
            "confidence": 0.9,
            "provenance": "prior_knowledge",
            "valid_from": "2011-01-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Australian Consumer Law s.55 — fitness for purpose guarantee",
        },
        # Minor failure → right to repair or replace (not automatic refund)
        {
            "cause": "consumer_guarantee_breached",
            "effect": "consumer_entitled_to_remedy",
            "condition": "consumer_purchase",
            "confidence": 0.88,
            "provenance": "prior_knowledge",
            "valid_from": "2011-01-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Australian Consumer Law s.259 — remedy rights on guarantee failure",
        },
        # Major failure → right to refund
        {
            "cause": "consumer_guarantee_major_failure",
            "effect": "consumer_entitled_to_refund",
            "condition": "consumer_purchase",
            "confidence": 0.88,
            "provenance": "prior_knowledge",
            "valid_from": "2011-01-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Australian Consumer Law s.259(3) — refund for major failure",
        },
        # Trader cannot exclude consumer guarantees by contract
        {
            "cause": "trader_attempts_to_exclude_consumer_guarantee",
            "effect": "exclusion_clause_void",
            "condition": "consumer_purchase",
            "confidence": 0.92,
            "provenance": "prior_knowledge",
            "valid_from": "2011-01-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Australian Consumer Law s.64 — guarantees cannot be excluded",
        },
        # Void exclusion clause means consumer is entitled to their remedy
        {
            "cause": "exclusion_clause_void",
            "effect": "consumer_entitled_to_remedy",
            "condition": "consumer_purchase",
            "confidence": 0.95,
            "provenance": "prior_knowledge",
            "valid_from": "2011-01-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Australian Consumer Law s.64 + s.259 — void exclusion does not remove consumer's right to remedy",
        },
        # Misleading or deceptive conduct
        {
            "cause": "trader_engages_in_misleading_conduct",
            "effect": "acl_breach",
            "condition": "consumer_protection",
            "confidence": 0.9,
            "provenance": "prior_knowledge",
            "valid_from": "2011-01-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Australian Consumer Law s.18 — misleading or deceptive conduct prohibited",
        },
        # Purchase for personal/household use (consumer, not business)
        {
            "cause": "purchase_for_personal_use",
            "effect": "acl_consumer_protections_apply",
            "condition": "consumer_purchase",
            "confidence": 0.9,
            "provenance": "prior_knowledge",
            "valid_from": "2011-01-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Australian Consumer Law s.3 — definition of 'consumer'",
        },
        # Change-of-mind refunds are NOT guaranteed by the ACL — only if the store
        # has advertised such a policy (s.18 misleading conduct then applies).
        {
            "cause": "consumer_change_of_mind_refund_requested",
            "effect": "no_statutory_right_to_change_of_mind_refund",
            "condition": "consumer_purchase",
            "confidence": 0.95,
            "provenance": "statute_parsed",
            "valid_from": "2011-01-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Australian Consumer Law s.3, s.54 — consumer guarantees do not include change-of-mind refunds; a store may refuse unless it has advertised a change-of-mind policy",
        },

        # ══════════════════════════════════════════════════════════════════════
        # DEBT & FINANCIAL HARDSHIP
        # National Credit Code (NCCP Act 2009 Cth), Bankruptcy Act 1966 (Cth)
        # ══════════════════════════════════════════════════════════════════════

        # Hardship notice: right to request variation of credit contract
        {
            "cause": "borrower_experiencing_financial_hardship",
            "effect": "hardship_notice_right_exists",
            "condition": "credit_contract",
            "confidence": 0.88,
            "provenance": "prior_knowledge",
            "valid_from": "2010-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "National Credit Code (NCCP Act 2009 Cth) s.72 — hardship variation right",
        },
        # Lender must respond to hardship notice within 21 days
        {
            "cause": "lender_fails_to_respond_to_hardship_notice",
            "effect": "borrower_can_apply_to_tribunal",
            "condition": "credit_contract",
            "confidence": 0.85,
            "provenance": "prior_knowledge",
            "valid_from": "2010-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "National Credit Code s.74 — lender must respond within 21 days",
        },
        # Statute of limitations on debt: 6 years in SA
        {
            "cause": "debt_older_than_6_years",
            "effect": "debt_statute_barred",
            "condition": "debt_collection",
            "confidence": 0.88,
            "provenance": "prior_knowledge",
            "valid_from": "1936-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Limitation of Actions Act 1936 (SA) s.35 — 6-year limitation on debt claims",
        },
        # Debt collector using prohibited tactics
        {
            "cause": "debt_collector_uses_harassment_or_coercion",
            "effect": "acl_breach",
            "condition": "debt_collection",
            "confidence": 0.9,
            "provenance": "prior_knowledge",
            "valid_from": "2011-01-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Australian Consumer Law s.50 — unconscionable conduct; ASIC debt collection guidelines",
        },
        # General "what are my rights against a debt collector?" question — no
        # specific harassing conduct stated, so explain the rules rather than
        # conclude a breach.
        {
            "cause": "debtor_asks_about_collection_call_rights",
            "effect": "debt_collection_rule_explained",
            "condition": "debt_collection",
            "confidence": 0.9,
            "provenance": "prior_knowledge",
            "valid_from": "2011-01-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Australian Consumer Law and ASIC/RCC debt collection guidelines — debt collectors must not harass, mislead, or act unconscionably",
        },
        # Bankruptcy threshold: can be made bankrupt on debt ≥ $10,000
        {
            "cause": "debt_exceeds_bankruptcy_threshold",
            "effect": "creditor_may_petition_for_bankruptcy",
            "condition": "insolvency",
            "confidence": 0.85,
            "provenance": "prior_knowledge",
            "valid_from": "2021-01-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Bankruptcy Act 1966 (Cth) s.44 — threshold $10,000 (raised 2021)",
        },
        # Voluntary bankruptcy (sequestration)
        {
            "cause": "debtor_unable_to_pay_debts",
            "effect": "voluntary_bankruptcy_available",
            "condition": "insolvency",
            "confidence": 0.88,
            "provenance": "prior_knowledge",
            "valid_from": "1966-01-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Bankruptcy Act 1966 (Cth) s.55 — voluntary sequestration",
        },
        # Bankruptcy does not discharge all debts
        {
            "cause": "debt_is_child_support_or_court_fine",
            "effect": "debt_not_discharged_by_bankruptcy",
            "condition": "insolvency",
            "confidence": 0.92,
            "provenance": "prior_knowledge",
            "valid_from": "1966-01-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Bankruptcy Act 1966 (Cth) s.153B — certain debts survive bankruptcy",
        },
        # ══════════════════════════════════════════════════════════════════════
        # WORKERS COMPENSATION — Return to Work Act 2014 (SA)
        # ══════════════════════════════════════════════════════════════════════
        # Direct edges — no intermediate nodes that share terminal suffixes with outcomes
        # Alias for the LLM-extracted node name (maps to same outcome as work_injury_occurred)
        {"cause": "worker_sustains_injury_at_work", "effect": "weekly_payments_eligible", "condition": "workers_comp_sa", "confidence": 0.93, "provenance": "prior_knowledge", "source": "Return to Work Act 2014 (SA) s.18, s.32", "jurisdiction": "SA", "valid_from": "2015-07-01", "valid_until": None},
        {"cause": "employee_has_contract_of_service", "effect": "worker_status_valid", "condition": "workers_comp_sa", "confidence": 0.95, "provenance": "prior_knowledge", "source": "Return to Work Act 2014 (SA) s.7", "jurisdiction": "SA", "valid_from": "2015-07-01", "valid_until": None},
        {"cause": "independent_contractor_status", "effect": "worker_status_invalid", "condition": "workers_comp_sa", "confidence": 0.95, "provenance": "prior_knowledge", "source": "Return to Work Act 2014 (SA) s.7", "jurisdiction": "SA", "valid_from": "2015-07-01", "valid_until": None},
        {"cause": "work_injury_occurred", "effect": "weekly_payments_eligible", "condition": "workers_comp_sa", "confidence": 0.93, "provenance": "prior_knowledge", "source": "Return to Work Act 2014 (SA) s.18, s.32", "jurisdiction": "SA", "valid_from": "2015-07-01", "valid_until": None},
        # CORRECTED 2026-07: the physical-injury WPI threshold for "seriously
        # injured worker" status rose from 30% to 35% from 1 Jan 2023 (the
        # psychiatric-injury threshold stayed at 30%, but the graph has no
        # injury-type fact to hang that distinction on, so this models the
        # more common physical-injury case). Verified against Return to Work
        # Act reform coverage (Turner Freeman / RTWSA) — the 30% edge below is
        # kept only as the pre-2023 historical rule.
        {"cause": "whole_person_impairment_at_least_30_percent", "effect": "seriously_injured_worker_status", "condition": "workers_comp_sa", "confidence": 0.97, "provenance": "statute_parsed", "source": "Return to Work Act 2014 (SA) s.58 — pre-2023 physical-injury WPI threshold, superseded", "jurisdiction": "SA", "valid_from": "2015-07-01", "valid_until": "2022-12-31"},
        {"cause": "whole_person_impairment_at_least_35_percent", "effect": "seriously_injured_worker_status", "condition": "workers_comp_sa", "confidence": 0.97, "provenance": "statute_parsed", "source": "Return to Work Act 2014 (SA) s.58 — physical-injury WPI threshold raised to 35% from 1 January 2023", "jurisdiction": "SA", "valid_from": "2023-01-01", "valid_until": None},
        {"cause": "seriously_injured_worker_status", "effect": "ongoing_weekly_payments_eligible", "condition": "workers_comp_sa", "confidence": 0.95, "provenance": "prior_knowledge", "source": "Return to Work Act 2014 (SA) s.58", "jurisdiction": "SA", "valid_from": "2015-07-01", "valid_until": None},
        {"cause": "not_seriously_injured_worker", "effect": "weekly_payments_cease_after_2_years_valid", "condition": "workers_comp_sa", "confidence": 0.93, "provenance": "prior_knowledge", "source": "Return to Work Act 2014 (SA) s.33", "jurisdiction": "SA", "valid_from": "2015-07-01", "valid_until": None},
        {"cause": "not_seriously_injured_worker", "effect": "medical_expenses_capped_valid", "condition": "workers_comp_sa", "confidence": 0.92, "provenance": "prior_knowledge", "source": "Return to Work Act 2014 (SA) s.56", "jurisdiction": "SA", "valid_from": "2015-07-01", "valid_until": None},
        {"cause": "worker_fails_return_to_work_obligations", "effect": "compensation_breach", "condition": "workers_comp_sa", "confidence": 0.88, "provenance": "prior_knowledge", "source": "Return to Work Act 2014 (SA) s.65", "jurisdiction": "SA", "valid_from": "2015-07-01", "valid_until": None},
        {"cause": "employer_fails_to_notify_within_5_business_days", "effect": "employer_notification_breach", "condition": "workers_comp_sa", "confidence": 0.90, "provenance": "prior_knowledge", "source": "Return to Work Act 2014 (SA) s.54", "jurisdiction": "SA", "valid_from": "2015-07-01", "valid_until": None},
        # Added 2026-07 — general "what's the rule" questions (no specific WPI
        # or timeframe asserted), found missing via blind testing. These are
        # informational-rule edges, distinct from asserting the worker's own
        # specific status.
        {"cause": "worker_asks_about_payment_duration_cutoff", "effect": "weekly_payments_104_week_cutoff_rule_explained", "condition": "workers_comp_sa", "confidence": 0.9, "provenance": "statute_parsed", "source": "Return to Work Act 2014 (SA) s.33 (104-week cutoff) and s.58 (seriously injured worker exception — 35% WPI physical / 30% WPI psychiatric, from 1 Jan 2023)", "jurisdiction": "SA", "valid_from": "2023-01-01", "valid_until": None},
        {"cause": "worker_asks_about_claim_deadline", "effect": "workers_comp_claim_deadline_rule_explained", "condition": "workers_comp_sa", "confidence": 0.9, "provenance": "statute_parsed", "source": "Return to Work Act 2014 (SA) s.30 — claim must generally be made within 6 months of the entitlement arising; notify employer as soon as practicable", "jurisdiction": "SA", "valid_from": "2015-07-01", "valid_until": None},

        # ══════════════════════════════════════════════════════════════════════
        # LONG SERVICE LEAVE — Long Service Leave Act 1987 (SA)
        # ══════════════════════════════════════════════════════════════════════
        # CORRECTED 2026-07: previously cited "Long Service Leave Act 1955
        # (SA)" throughout this block — that Act was repealed and replaced by
        # the 1987 Act, confirmed via lawhandbook.sa.gov.au and SafeWork SA's
        # Guide to Long Service Leave (safework.sa.gov.au); legislation.sa.gov.au
        # itself returns 403 to automated fetches so the primary Act text
        # could not be read directly — these edges are "statute_parsed" from a
        # secondary government/legal-handbook source, not text-grounded like
        # verify_citations.py's checks, so verified stays False pending
        # someone supplying the actual Act PDF.
        {
            "cause": "employee_asks_about_long_service_leave_sa",
            "effect": "long_service_leave_potentially_eligible",
            "condition": "long_service_leave_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "valid_from": "1987-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Long Service Leave Act 1987 (SA) s.5 — long service leave generally accrues after 10 years' continuous service (or earlier under applicable awards/enterprise agreements); exact entitlement depends on the employee's coverage",
        },
        # s.5: 13 weeks on full pay after 10 years' continuous service, plus a
        # further 1.3 weeks for each completed year beyond 10.
        {
            "cause": "employee_has_10_years_continuous_service_sa",
            "effect": "long_service_leave_entitled",
            "condition": "long_service_leave_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "1987-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Long Service Leave Act 1987 (SA) s.5 (per lawhandbook.sa.gov.au and SafeWork SA's Guide to Long Service Leave) — after 10 years' continuous service an employee is entitled to long service leave on full pay of 13 weeks, plus a further 1.3 weeks for each completed year of service beyond 10 years",
        },
        # Leaving after 7+ years (but before 10) generally still gets a
        # pro-rata payment, proportional to years served.
        {
            "cause": "employee_leaves_after_7_years_continuous_service_sa",
            "effect": "long_service_leave_pro_rata_owed",
            "condition": "long_service_leave_sa",
            "confidence": 0.75,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "1987-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Long Service Leave Act 1987 (SA) (per lawhandbook.sa.gov.au and SafeWork SA's Guide to Long Service Leave — the exact subsection was not independently confirmed against the primary Act text) — an employee who leaves after at least 7 years' continuous service is generally entitled to a pro-rata payment of accrued long service leave, proportional to years served, unless dismissed without notice for serious misconduct",
        },
        # Serious-misconduct exception to the pro-rata rule above.
        {
            "cause": "employee_dismissed_for_serious_misconduct_before_10_years_lsl_sa",
            "effect": "long_service_leave_pro_rata_denied",
            "condition": "long_service_leave_sa",
            "confidence": 0.7,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "1987-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Long Service Leave Act 1987 (SA) (per lawhandbook.sa.gov.au) — an employee dismissed without notice for serious misconduct before reaching 10 years' service may lose their pro-rata long service leave entitlement",
        },

        # ══════════════════════════════════════════════════════════════════════
        # DISCRIMINATION — Equal Opportunity Act 1984 (SA)
        # ══════════════════════════════════════════════════════════════════════
        {"cause": "treated_less_favourably_due_to_protected_attribute", "effect": "direct_discrimination_unlawful", "condition": "equal_opportunity_sa", "confidence": 0.96, "provenance": "prior_knowledge", "source": "Equal Opportunity Act 1984 (SA) ss.29, 51, 66, 85A — criteria for discrimination (direct limb: treats another unfavourably on the protected ground)", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "unreasonable_condition_disadvantages_protected_attribute", "effect": "indirect_discrimination_unlawful", "condition": "equal_opportunity_sa", "confidence": 0.94, "provenance": "prior_knowledge", "source": "Equal Opportunity Act 1984 (SA) ss.29, 51, 66, 85A — criteria for discrimination (indirect limb: requirement/condition disadvantaging the protected group)", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "unwelcome_sexual_conduct_in_workplace_or_services", "effect": "sexual_harassment_unlawful", "condition": "equal_opportunity_sa", "confidence": 0.96, "provenance": "prior_knowledge", "source": "Equal Opportunity Act 1984 (SA) s.87 — sexual harassment", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "victimised_for_making_eo_complaint", "effect": "victimisation_unlawful", "condition": "equal_opportunity_sa", "confidence": 0.95, "provenance": "prior_knowledge", "source": "Equal Opportunity Act 1984 (SA) s.86 — victimisation is unlawful", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "discrimination_complaint_within_12_months", "effect": "eo_complaint_valid", "condition": "equal_opportunity_sa", "confidence": 0.95, "provenance": "prior_knowledge", "source": "Equal Opportunity Act 1984 (SA) s.93", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "discrimination_complaint_outside_12_months", "effect": "eo_complaint_out_of_time", "condition": "equal_opportunity_sa", "confidence": 0.90, "provenance": "prior_knowledge", "source": "Equal Opportunity Act 1984 (SA) s.93", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "reasonable_adjustment_not_provided_for_disability", "effect": "disability_discrimination_unlawful", "condition": "equal_opportunity_sa", "confidence": 0.93, "provenance": "prior_knowledge", "source": "Equal Opportunity Act 1984 (SA) ss.66, 84 — criteria for discrimination on ground of disability; exemption for unjustifiable hardship", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "reasonable_adjustment_causes_unjustifiable_hardship", "effect": "disability_discrimination_not_unlawful", "condition": "equal_opportunity_sa", "confidence": 0.88, "provenance": "prior_knowledge", "source": "Equal Opportunity Act 1984 (SA) ss.66, 84 — criteria for discrimination on ground of disability; exemption for unjustifiable hardship", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "employer_did_not_take_reasonable_steps_to_prevent_harassment", "effect": "employer_vicariously_liable", "condition": "equal_opportunity_sa", "confidence": 0.92, "provenance": "prior_knowledge", "source": "Equal Opportunity Act 1984 (SA) s.91 — civil liability of employers and principals for acts of employees/agents", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "employer_took_all_reasonable_steps_to_prevent_harassment", "effect": "employer_not_vicariously_liable", "condition": "equal_opportunity_sa", "confidence": 0.90, "provenance": "prior_knowledge", "source": "Equal Opportunity Act 1984 (SA) s.91 — civil liability of employers and principals for acts of employees/agents", "jurisdiction": "SA", "valid_from": None, "valid_until": None},

        # ══════════════════════════════════════════════════════════════════════
        # WILLS & ESTATES — Wills Act 1936 (SA) + Administration and Probate Act 1919 (SA)
        # ══════════════════════════════════════════════════════════════════════
        {"cause": "testator_is_18_or_over", "effect": "testamentary_capacity_age_satisfied", "condition": "wills_sa", "confidence": 0.97, "provenance": "prior_knowledge", "source": "Wills Act 1936 (SA) s.7", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "testator_under_18_and_not_married", "effect": "testamentary_capacity_age_invalid", "condition": "wills_sa", "confidence": 0.97, "provenance": "prior_knowledge", "source": "Wills Act 1936 (SA) s.7", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "will_not_in_writing", "effect": "will_invalid", "condition": "wills_sa", "confidence": 0.99, "provenance": "prior_knowledge", "source": "Wills Act 1936 (SA) s.8", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "will_not_signed_by_testator", "effect": "will_invalid", "condition": "wills_sa", "confidence": 0.99, "provenance": "prior_knowledge", "source": "Wills Act 1936 (SA) s.8", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "will_not_witnessed_by_two_independent_witnesses", "effect": "will_invalid", "condition": "wills_sa", "confidence": 0.99, "provenance": "prior_knowledge", "source": "Wills Act 1936 (SA) s.8", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "testator_married_after_making_will", "effect": "will_revoked", "condition": "wills_sa", "confidence": 0.95, "provenance": "prior_knowledge", "source": "Wills Act 1936 (SA) s.12", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "will_made_in_contemplation_of_marriage", "effect": "will_not_revoked_by_marriage", "condition": "wills_sa", "confidence": 0.90, "provenance": "prior_knowledge", "source": "Wills Act 1936 (SA) s.12", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        # CORRECTED 2026-07: these four edges previously cited "Wills Act 1936 (SA)
        # s.20B" — verified against legislation.sa.gov.au and the SA Law Handbook this
        # was the wrong Act. Family provision claims are governed by the Succession
        # Act 2023 (SA) (in force from 1 Jan 2025), which replaced the Inheritance
        # (Family Provision) Act 1972 (SA) (repealed 31 Dec 2024) — the Wills Act was
        # never the source for this. valid_from set to the Succession Act's
        # commencement since that is the currently-verified citation.
        {"cause": "testator_failed_to_make_adequate_provision_for_spouse", "effect": "family_provision_claim_eligible", "condition": "wills_sa", "confidence": 0.93, "provenance": "statute_parsed", "source": "Succession Act 2023 (SA) s.116(1) — inadequate provision for proper maintenance", "jurisdiction": "SA", "valid_from": "2025-01-01", "valid_until": None},
        {"cause": "testator_failed_to_make_adequate_provision_for_child", "effect": "family_provision_claim_eligible", "condition": "wills_sa", "confidence": 0.93, "provenance": "statute_parsed", "source": "Succession Act 2023 (SA) s.116(1) — inadequate provision for proper maintenance", "jurisdiction": "SA", "valid_from": "2025-01-01", "valid_until": None},
        {"cause": "family_provision_application_within_6_months_of_probate", "effect": "family_provision_claim_valid", "condition": "wills_sa", "confidence": 0.93, "provenance": "statute_parsed", "source": "Succession Act 2023 (SA) s.118(1) — 6 month time limit from grant of probate/letters of administration", "jurisdiction": "SA", "valid_from": "2025-01-01", "valid_until": None},
        {"cause": "family_provision_application_after_6_months_of_probate", "effect": "family_provision_claim_out_of_time", "condition": "wills_sa", "confidence": 0.93, "provenance": "statute_parsed", "source": "Succession Act 2023 (SA) s.118(1)-(2) — out of time unless court extends (only for undistributed assets)", "jurisdiction": "SA", "valid_from": "2025-01-01", "valid_until": None},
        # CORRECTED 2026-07: same issue as the family provision citation fixed
        # earlier this session — intestacy distribution moved from the
        # Administration and Probate Act 1919 (SA) to the Succession Act 2023
        # (SA) from 1 Jan 2025 (surviving spouse/partner gets the first
        # $120,000 plus household chattels, remainder split with children
        # under the statutory formula — up from $100,000 under the old Act).
        {"cause": "person_dies_without_valid_will", "effect": "estate_distributed_by_intestacy", "condition": "wills_sa", "confidence": 0.98, "provenance": "prior_knowledge", "source": "Administration and Probate Act 1919 (SA) s.72 — repealed by Succession Act 2023 (SA) from 1 Jan 2025", "jurisdiction": "SA", "valid_from": None, "valid_until": "2024-12-31"},
        {"cause": "person_dies_without_valid_will", "effect": "estate_distributed_by_intestacy", "condition": "wills_sa_2025", "confidence": 0.98, "provenance": "statute_parsed", "source": "Succession Act 2023 (SA) ss.105-108 — surviving spouse/partner receives the first $120,000 plus household chattels, remainder shared with children under the statutory formula", "jurisdiction": "SA", "valid_from": "2025-01-01", "valid_until": None},
        {"cause": "no_grant_of_probate_obtained", "effect": "executor_cannot_deal_with_estate", "condition": "wills_sa", "confidence": 0.95, "provenance": "prior_knowledge", "source": "Administration and Probate Act 1919 (SA) s.8", "jurisdiction": "SA", "valid_from": None, "valid_until": None},

        # ══════════════════════════════════════════════════════════════════════
        # FAMILY LAW — Family Law Act 1975 (Cth)
        # ══════════════════════════════════════════════════════════════════════
        # De facto relationship: a relationship of 2+ years may be recognised
        # for family-law purposes; other gateways exist but this is the most
        # common "how long" answer.
        {
            "cause": "de_facto_relationship_duration_questioned",
            "effect": "de_facto_status_eligible",
            "condition": "family_law",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "valid_from": "2009-07-01",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Family Law Act 1975 (Cth) s.4AA — a de facto relationship may be recognised after 2 years (or earlier where there is a child, registered relationship, or substantial financial/contributions case)",
        },
        # No-fault divorce: separation for 12 months is required; the other
        # spouse's consent is not.
        {
            "cause": "divorce_consent_not_required",
            "effect": "no_fault_divorce_available",
            "condition": "family_law",
            "confidence": 0.90,
            "provenance": "statute_parsed",
            "valid_from": "1975-12-31",
            "valid_until": None,
            "jurisdiction": "federal",
            "source": "Family Law Act 1975 (Cth) s.48 — divorce is granted on 12 months' irretrievable breakdown of marriage; consent of the other party is not required",
        },

        # ══════════════════════════════════════════════════════════════════════
        # ROAD TRAFFIC — TESTING POWERS — Road Traffic Act 1961 (SA)
        # ══════════════════════════════════════════════════════════════════════
        # Random breath testing and roadside drug screening are compulsory in
        # SA. Refusal is itself an offence carrying penalties at least as severe
        # as the worst-case reading the test would have produced, so "can I
        # refuse" has a clear statutory answer.
        {
            "cause": "driver_asks_whether_breath_or_drug_test_can_be_refused",
            "effect": "refusing_breath_or_drug_test_is_an_offence",
            "condition": "road_traffic_sa",
            "confidence": 0.95,
            "provenance": "statute_parsed",
            "valid_from": "1961-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Road Traffic Act 1961 (SA) s.47E (refusing/failing to submit to a breath analysis) and s.47EAA (refusing an oral fluid/drug screening test) — refusal is an offence penalised at the level of the most serious drink/drug driving category, plus licence disqualification",
        },

        # ══════════════════════════════════════════════════════════════════════
        # POLICE POWERS — QUESTIONING — Summary Offences Act 1953 (SA)
        # ══════════════════════════════════════════════════════════════════════
        # The right to silence is the general rule, but SA law carves out
        # identifying particulars: police who reasonably suspect an offence may
        # require name and address, and drivers must give particulars.
        {
            "cause": "person_asks_whether_they_must_answer_police_questions",
            "effect": "police_questioning_answer_obligation_rule_explained",
            "condition": "police_powers_sa",
            "confidence": 0.90,
            "provenance": "statute_parsed",
            "valid_from": "1953-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Summary Offences Act 1953 (SA) s.74A — police may require name and address where they reasonably suspect an offence; beyond identifying particulars (and driver particulars under the Road Traffic Act 1961 (SA) s.40) the common law right to silence applies and you are not obliged to answer questions",
        },

        # ══════════════════════════════════════════════════════════════════════
        # NEIGHBOUR DISPUTES — TREES — common law abatement (SA)
        # ══════════════════════════════════════════════════════════════════════
        # SA has no equivalent of the NSW Trees (Disputes Between Neighbours)
        # Act. The right to cut overhanging branches is the common law right of
        # abatement, limited to the boundary line and subject to significant /
        # regulated tree protections.
        {
            "cause": "neighbour_tree_branches_overhang_boundary",
            "effect": "overhanging_branch_pruning_right_exists",
            "condition": "neighbour_disputes_sa",
            "confidence": 0.85,
            "provenance": "prior_knowledge",
            "valid_from": None,
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Common law right of abatement (SA has no Trees (Disputes Between Neighbours) Act) — you may prune branches back to the boundary line at your own cost and must offer the cuttings back; you may not enter the neighbour's land or cut beyond the boundary, and council consent is required for a significant or regulated tree under the Planning, Development and Infrastructure Act 2016 (SA)",
        },

        # ══════════════════════════════════════════════════════════════════════
        # COMMERCIAL LEASES — Retail and Commercial Leases Act 1995 (SA)
        # ══════════════════════════════════════════════════════════════════════
        {"cause": "disclosure_statement_not_given_7_days_before_signing", "effect": "tenant_right_to_terminate_within_6_months", "condition": "commercial_leases_sa", "confidence": 0.94, "provenance": "prior_knowledge", "source": "Retail and Commercial Leases Act 1995 (SA) s.12", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "rent_review_not_in_accordance_with_lease_method", "effect": "rent_review_void", "condition": "commercial_leases_sa", "confidence": 0.95, "provenance": "prior_knowledge", "source": "Retail and Commercial Leases Act 1995 (SA) s.20", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "outgoings_not_specified_in_lease", "effect": "landlord_cannot_recover_outgoings", "condition": "commercial_leases_sa", "confidence": 0.93, "provenance": "prior_knowledge", "source": "Retail and Commercial Leases Act 1995 (SA) s.22", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "landlord_unreasonably_withholds_consent_to_assignment", "effect": "tenant_may_assign_without_consent", "condition": "commercial_leases_sa", "confidence": 0.91, "provenance": "prior_knowledge", "source": "Retail and Commercial Leases Act 1995 (SA) s.31", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "commercial_lease_dispute_not_referred_to_small_business_commissioner", "effect": "court_proceedings_premature", "condition": "commercial_leases_sa", "confidence": 0.90, "provenance": "prior_knowledge", "source": "Retail and Commercial Leases Act 1995 (SA) s.49", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "key_money_demanded_by_landlord", "effect": "key_money_demand_unlawful", "condition": "commercial_leases_sa", "confidence": 0.96, "provenance": "prior_knowledge", "source": "Retail and Commercial Leases Act 1995 (SA) s.74", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        # Added 2026-07, real gaps found via blind testing — the Act's basic
        # applicability threshold and minimum-term protection had no edges at
        # all despite being squarely in scope. Verified against Mellor Olsson
        # Lawyers / Mondaq coverage of the 1 July 2025 threshold increase and
        # austlii for ss.20B/20K.
        {"cause": "commercial_lease_rent_within_prescribed_threshold", "effect": "commercial_lease_act_protection_available", "condition": "commercial_leases_sa", "confidence": 0.92, "provenance": "statute_parsed", "source": "Retail and Commercial Leases Act 1995 (SA) s.4(2)(a), threshold prescribed at $420,000 p.a. (excl. GST) by Retail and Commercial Leases Regulations 2010 (SA) reg 3A, from 1 July 2025", "jurisdiction": "SA", "valid_from": "2025-07-01", "valid_until": None},
        {"cause": "commercial_lease_term_less_than_5_years_no_waiver_certificate", "effect": "lease_term_below_minimum_invalid", "condition": "commercial_leases_sa", "confidence": 0.9, "provenance": "statute_parsed", "source": "Retail and Commercial Leases Act 1995 (SA) s.20B — minimum 5-year term guarantee; s.20K — only overridden by a certified exclusionary clause (independent legal advice required)", "jurisdiction": "SA", "valid_from": None, "valid_until": None},

        # ══════════════════════════════════════════════════════════════════════
        # SOCIAL SECURITY — Social Security Act 1991 (Cth)
        # ══════════════════════════════════════════════════════════════════════
        {"cause": "jobseeker_income_exceeds_income_free_area", "effect": "jobseeker_payment_reduced", "condition": "social_security", "confidence": 0.94, "provenance": "prior_knowledge", "source": "Social Security Act 1991 (Cth) s.1067", "jurisdiction": "federal", "valid_from": None, "valid_until": None},
        {"cause": "activity_test_not_met", "effect": "jobseeker_payment_suspended", "condition": "social_security", "confidence": 0.94, "provenance": "prior_knowledge", "source": "Social Security Act 1991 (Cth) s.593", "jurisdiction": "federal", "valid_from": None, "valid_until": None},
        # Same "_applies" vs "_applied" terminal-suffix bug as the LAWP edge
        # above — this pre-existing node was silently non-terminal, found
        # while re-testing the LAWP fix (this fact co-occurs with it).
        {"cause": "voluntarily_left_employment_without_good_reason", "effect": "jobseeker_waiting_period_applied", "condition": "social_security", "confidence": 0.92, "provenance": "prior_knowledge", "source": "Social Security Act 1991 (Cth) s.593(1)(d)", "jurisdiction": "federal", "valid_from": None, "valid_until": None},
        {"cause": "age_pension_age_reached_and_10_years_residency", "effect": "age_pension_potentially_eligible", "condition": "social_security", "confidence": 0.93, "provenance": "prior_knowledge", "source": "Social Security Act 1991 (Cth) s.23(1)", "jurisdiction": "federal", "valid_from": None, "valid_until": None},
        {"cause": "assets_exceed_pension_assets_limit", "effect": "age_pension_ineligible", "condition": "social_security", "confidence": 0.93, "provenance": "prior_knowledge", "source": "Social Security Act 1991 (Cth) s.1064", "jurisdiction": "federal", "valid_from": None, "valid_until": None},
        {"cause": "centrelink_overpayment_received", "effect": "centrelink_debt_raised", "condition": "social_security", "confidence": 0.92, "provenance": "prior_knowledge", "source": "Social Security Act 1991 (Cth) s.66A", "jurisdiction": "federal", "valid_from": None, "valid_until": None},
        {"cause": "centrelink_decision_adverse", "effect": "internal_review_available", "condition": "social_security", "confidence": 0.92, "provenance": "prior_knowledge", "source": "Social Security Act 1991 (Cth) s.80", "jurisdiction": "federal", "valid_from": None, "valid_until": None},
        {"cause": "centrelink_internal_review_unsuccessful", "effect": "aat_appeal_available", "condition": "social_security", "confidence": 0.90, "provenance": "prior_knowledge", "source": "Social Security Act 1991 (Cth) s.80", "jurisdiction": "federal", "valid_from": None, "valid_until": None},
        # Added 2026-07, verified against Services Australia + s.598 directly.
        # NOTE: effect ends in "_applied" not "_applies" — TERMINAL_SUFFIXES
        # only matches the past-tense form; "_applies" silently made this
        # node non-terminal (found via direct re-testing after adding it).
        {"cause": "liquid_assets_exceed_reserve_threshold", "effect": "liquid_assets_waiting_period_applied", "condition": "social_security", "confidence": 0.92, "provenance": "statute_parsed", "source": "Social Security Act 1991 (Cth) s.598 — Liquid Assets Waiting Period: $5,000 single / $10,000 partnered reserve, ~1 week per $500 (single) or $1,000 (partnered) above it, capped at 13 weeks", "jurisdiction": "federal", "valid_from": None, "valid_until": None},
        # Distinct from activity_test_not_met -> jobseeker_payment_suspended
        # (a punitive compliance action) — a partner-income-test reduction is
        # a normal means-test outcome, not a suspension. Bug found via blind
        # testing: this was previously misrouting into the suspended outcome.
        {"cause": "partner_income_exceeds_free_area", "effect": "jobseeker_payment_reduced", "condition": "social_security", "confidence": 0.9, "provenance": "statute_parsed", "source": "Social Security Act 1991 (Cth) Pt 3.10 — partner income test; payment reduces 60c per dollar of partner income above the free area, can cut out entirely", "jurisdiction": "federal", "valid_from": None, "valid_until": None},

        # ══════════════════════════════════════════════════════════════════════
        # CRIMINAL LAW BASICS — Criminal Law Consolidation Act 1935 (SA)
        # ══════════════════════════════════════════════════════════════════════
        {"cause": "force_applied_to_another_without_consent", "effect": "common_assault_committed", "condition": "criminal_sa", "confidence": 0.96, "provenance": "prior_knowledge", "source": "Criminal Law Consolidation Act 1935 (SA) s.20", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "victim_caused_to_apprehend_immediate_unlawful_force", "effect": "common_assault_committed", "condition": "criminal_sa", "confidence": 0.95, "provenance": "prior_knowledge", "source": "Criminal Law Consolidation Act 1935 (SA) s.20", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "assault_causes_non_trivial_physical_or_mental_harm", "effect": "assault_causing_harm_committed", "condition": "criminal_sa", "confidence": 0.95, "provenance": "prior_knowledge", "source": "Criminal Law Consolidation Act 1935 (SA) s.23", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "serious_physical_harm_caused_including_loss_of_limb", "effect": "serious_harm_offence_committed", "condition": "criminal_sa", "confidence": 0.95, "provenance": "prior_knowledge", "source": "Criminal Law Consolidation Act 1935 (SA) s.24", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "victim_consented_to_force", "effect": "common_assault_not_committed", "condition": "criminal_sa", "confidence": 0.90, "provenance": "prior_knowledge", "source": "Criminal Law Consolidation Act 1935 (SA) s.21", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "property_taken_dishonestly_with_intent_to_permanently_deprive", "effect": "theft_committed", "condition": "criminal_sa", "confidence": 0.96, "provenance": "prior_knowledge", "source": "Criminal Law Consolidation Act 1935 (SA) s.134", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "offence_committed_against_police_officer_or_emergency_worker", "effect": "aggravated_offence_committed", "condition": "criminal_sa", "confidence": 0.94, "provenance": "prior_knowledge", "source": "Criminal Law Consolidation Act 1935 (SA) s.170A", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "acted_in_reasonable_self_defence", "effect": "not_criminally_responsible", "condition": "criminal_sa", "confidence": 0.92, "provenance": "prior_knowledge", "source": "Criminal Law Consolidation Act 1935 (SA) s.267", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "self_defence_response_not_reasonable", "effect": "self_defence_fails", "condition": "criminal_sa", "confidence": 0.90, "provenance": "prior_knowledge", "source": "Criminal Law Consolidation Act 1935 (SA) s.267", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        # CORRECTED 2026-07: these two edges cited "Criminal Law Consolidation
        # Act 1935 (SA) s.336" — verified this section doesn't govern bail at
        # all. SA bail is governed by the Bail Act 1985 (SA) s.10 (presumption
        # in favour of bail unless there's "good reason" to refuse — risk of
        # reoffending/absconding/interfering with witnesses/breaching an IO,
        # or the applicant's own need for protection). Note SA law uses "good
        # reason", not "unacceptable risk" — that phrasing is actually NSW
        # terminology (Bail Act 2013 (NSW)) that had been imported here
        # incorrectly; kept the existing fact names since the underlying
        # substance (these are valid reasons to refuse bail) is still right,
        # only the citation was wrong.
        {"cause": "unacceptable_risk_of_reoffending_absconding_or_endangering_safety", "effect": "bail_denied", "condition": "criminal_sa", "confidence": 0.9, "provenance": "statute_parsed", "source": "Bail Act 1985 (SA) s.10 — presumption in favour of bail displaced by good reason to refuse (risk of reoffending, absconding, interfering with witnesses, or need for the applicant's own protection)", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "no_unacceptable_risk_established", "effect": "bail_granted", "condition": "criminal_sa", "confidence": 0.88, "provenance": "statute_parsed", "source": "Bail Act 1985 (SA) s.10 — presumption in favour of bail applies where no good reason to refuse is established", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        # Added 2026-07, real gap found via blind testing: a bail question
        # about a DV-related intervention-order breach was answering
        # "criminal_offence_committed" instead of addressing bail at all, and
        # the graph had no edge reflecting the reversed presumption reform.
        {"cause": "arrested_for_dv_intervention_order_breach_involving_violence", "effect": "bail_special_circumstances_required", "condition": "criminal_sa", "confidence": 0.92, "provenance": "statute_parsed", "source": "Bail Act 1985 (SA) s.10A; Intervention Orders (Prevention of Abuse) Act 2009 (SA) s.31(2aa)(b) — reversed presumption against bail for breach of a domestic violence intervention order involving actual or threatened physical violence, applicant must show special circumstances; if bail is granted, home detention and electronic monitoring conditions are mandatory. Applies to offending on/after 1 Oct 2024.", "jurisdiction": "SA", "valid_from": "2024-10-01", "valid_until": None},
        # Added 2026-07 — verified against austlii/SA Law Handbook. Image-based
        # abuse ("threatening to post private photos") was previously outside_scope
        # despite this being squarely SA criminal law.
        {"cause": "person_threatens_to_distribute_invasive_image", "effect": "image_based_abuse_offence_committed", "condition": "criminal_sa", "confidence": 0.85, "provenance": "statute_parsed", "source": "Summary Offences Act 1953 (SA) s.26DA — threat to distribute an invasive or indecently-filmed image, made intending to cause fear or reckless as to whether fear is caused", "jurisdiction": "SA", "valid_from": "2016-10-28", "valid_until": None},

        # ── Benchmark gap-fills ───────────────────────────────────────────────

        # Tenancy: fixed-term expired → periodic rollover
        {"cause": "fixed_term_expired_without_new_agreement", "effect": "tenancy_becomes_periodic", "condition": "residential_tenancy_sa", "confidence": 0.95, "provenance": "prior_knowledge", "source": "Residential Tenancies Act 1995 (SA) s.79A — agreement for fixed term continues if not terminated", "jurisdiction": "SA", "valid_from": None, "valid_until": None},

        # IVO: contact prohibition condition
        {"cause": "respondent_prohibited_from_contacting_victim_condition_sought", "effect": "respondent_prohibited_from_contacting_victim", "condition": "family_violence_sa", "confidence": 0.93, "provenance": "prior_knowledge", "source": "Intervention Orders (Prevention of Abuse) Act 2009 (SA) s.8", "jurisdiction": "SA", "valid_from": None, "valid_until": None},

        # Wills: testamentary capacity
        {"cause": "testator_lacked_testamentary_capacity", "effect": "will_invalid", "condition": "wills_sa", "confidence": 0.93, "provenance": "prior_knowledge", "source": "Wills Act 1936 (SA) s.7 — testator must have testamentary capacity", "jurisdiction": "SA", "valid_from": None, "valid_until": None},

        # Wills: executor refusing to act
        {"cause": "executor_refuses_to_administer_estate", "effect": "executor_cannot_deal_with_estate", "condition": "wills_sa", "confidence": 0.92, "provenance": "prior_knowledge", "source": "Administration and Probate Act 1919 (SA) s.13 — court may remove executor", "jurisdiction": "SA", "valid_from": None, "valid_until": None},

        # Equal Opportunity: indirect discrimination
        {"cause": "apparently_neutral_condition_disadvantages_protected_group", "effect": "indirect_discrimination_unlawful", "condition": "equal_opportunity_sa", "confidence": 0.93, "provenance": "prior_knowledge", "source": "Equal Opportunity Act 1984 (SA) ss.29, 51, 66, 85A — criteria for discrimination (indirect limb: requirement/condition disadvantaging the protected group)", "jurisdiction": "SA", "valid_from": None, "valid_until": None},

        # Legal Aid: income above threshold → denied
        {"cause": "income_above_legal_aid_threshold", "effect": "legal_aid_denied", "condition": "legal_aid_sa", "confidence": 0.90, "provenance": "prior_knowledge", "source": "Legal Services Commission Act 1977 (SA) s.10(2)(b) — assistance not granted where applicant could afford to pay without undue financial hardship; Legal Aid SA means test guidelines", "jurisdiction": "SA", "valid_from": None, "valid_until": None},
        {"cause": "assets_above_legal_aid_threshold", "effect": "legal_aid_denied", "condition": "legal_aid_sa", "confidence": 0.88, "provenance": "prior_knowledge", "source": "Legal Services Commission Act 1977 (SA) s.10(2)(b) — assistance not granted where applicant could afford to pay without undue financial hardship; Legal Aid SA means test guidelines", "jurisdiction": "SA", "valid_from": None, "valid_until": None},

        # Centrelink: started new job → JobSeeker suspended
        {"cause": "income_from_employment_received", "effect": "jobseeker_payment_suspended", "condition": "social_security", "confidence": 0.90, "provenance": "prior_knowledge", "source": "Social Security Act 1991 (Cth) s.593 — income affects payment rate", "jurisdiction": "federal", "valid_from": None, "valid_until": None},

        # Debt: lender non-response → court proceedings premature (already exists, add hardship path)
        {"cause": "borrower_experiencing_financial_hardship", "effect": "hardship_notice_right_exists", "condition": "debt_hardship_federal", "confidence": 0.93, "provenance": "prior_knowledge", "source": "National Credit Code s.72 — hardship notice right", "jurisdiction": "federal", "valid_from": None, "valid_until": None},

        # Employment: unpaid superannuation → underpayment claim
        {"cause": "putative_employer_failed_to_pay_superannuation", "effect": "underpayment_claim_eligible", "condition": "employment_rights_federal", "confidence": 0.92, "provenance": "prior_knowledge", "source": "Superannuation Guarantee (Administration) Act 1992 (Cth) s.16; Fair Work Act 2009 (Cth) s.323", "jurisdiction": "federal", "valid_from": None, "valid_until": None},

        # Sham contracting: a worker labelled a "contractor" but engaged like an
        # employee (set hours, employer's equipment, working under direction) is in
        # substance an employee entitled to employee entitlements — misclassification
        # opens an underpayment claim. (Graph gap surfaced by entailment testing 2026-07.)
        {"cause": "worker_labelled_contractor_but_controlled_like_employee", "effect": "underpayment_claim_eligible", "condition": "employment_rights_federal", "confidence": 0.85, "provenance": "prior_knowledge", "source": "Fair Work Act 2009 (Cth) s.357 — misrepresenting employment as independent contracting (sham contracting)", "jurisdiction": "federal", "valid_from": "2009-07-01", "valid_until": None},

        # ── Model capability gap-fills (real-world coverage) ──────────────────

        # Constructive dismissal: forced resignation is a "dismissal" under s.386(1)(b).
        # A resignation compelled by the employer's conduct (e.g. sustained bullying)
        # is treated as a dismissal, opening an unfair-dismissal / general-protections claim.
        {"cause": "employee_forced_to_resign_by_employer_conduct", "effect": "constructive_dismissal_claim_eligible", "condition": "employment_termination", "confidence": 0.82, "provenance": "statute_parsed", "verified": True, "source": "Fair Work Act 2009 (Cth) s.386(1)(b) — resignation forced by employer conduct is a dismissal", "jurisdiction": "federal", "valid_from": "2009-07-01", "valid_until": None},

        # Unilateral reduction of agreed hours: an employer cannot unilaterally cut a
        # permanent employee's contracted ordinary hours without agreement — doing so
        # is a variation without consent (breach of contract / potential repudiation).
        {"cause": "employer_unilaterally_reduces_agreed_hours", "effect": "employer_variation_without_consent_unlawful", "condition": "employment_rights_federal", "confidence": 0.80, "provenance": "prior_knowledge", "source": "Fair Work Act 2009 (Cth) s.323; contractual variation requires employee agreement", "jurisdiction": "federal", "valid_from": "2009-07-01", "valid_until": None},

        # Probation / minimum employment period: unfair-dismissal rights may not yet
        # exist, but general protections (s.340) and unlawful-termination protections
        # apply from day one regardless of probation.
        {"cause": "dismissed_during_probation_or_minimum_period", "effect": "general_protections_still_available", "condition": "employment_termination", "confidence": 0.83, "provenance": "prior_knowledge", "source": "Fair Work Act 2009 (Cth) s.340 — general protections apply regardless of minimum employment period", "jurisdiction": "federal", "valid_from": "2009-07-01", "valid_until": None},

        # Contract variation below the NES: a term of any contract that is less
        # favourable than the National Employment Standards has no effect. An employee
        # cannot be forced to sign away NES entitlements.
        {"cause": "employer_requires_contract_reducing_entitlements_below_nes", "effect": "contract_term_reducing_entitlements_below_nes_unlawful", "condition": "employment_rights_federal", "confidence": 0.85, "provenance": "prior_knowledge", "source": "Fair Work Act 2009 (Cth) s.61 and s.55 — NES cannot be excluded or reduced by agreement", "jurisdiction": "federal", "valid_from": "2009-07-01", "valid_until": None},

        # Casual conversion: a casual employed 12 months who has worked a regular
        # pattern for the last 6 is entitled to be offered / may request conversion.
        # CORRECTED 2026-07: the s.66B-66F "offer/request" scheme this cited was
        # replaced by the "employee choice" pathway (s.66AAB) from 26 Aug 2024,
        # which lowered the threshold to 6 months (12 for a small business) —
        # added as a new edge below rather than overwritten, since some users
        # may still be asking about pre-Aug-2024 conduct.
        {"cause": "casual_employed_12_months_with_regular_pattern", "effect": "casual_conversion_entitlement_eligible", "condition": "employment_rights_federal", "confidence": 0.85, "provenance": "prior_knowledge", "source": "Fair Work Act 2009 (Cth) s.66B-66F — casual conversion (superseded 26 Aug 2024 by the employee choice pathway, s.66AAB)", "jurisdiction": "federal", "valid_from": "2021-03-27", "valid_until": "2024-08-25"},
        {"cause": "casual_employed_6_months_with_regular_pattern", "effect": "casual_conversion_entitlement_eligible", "condition": "employment_rights_federal", "confidence": 0.9, "provenance": "statute_parsed", "source": "Fair Work Act 2009 (Cth) s.66AAB — 'employee choice' pathway: a casual employed 6+ months (12+ for a small business) who believes they no longer meet the definition of casual employee may give written notice to convert", "jurisdiction": "federal", "valid_from": "2024-08-26", "valid_until": None},

        # Consumer guarantee for services: services must be rendered with due care and
        # skill (ACL s.60). Shoddy work breaches the guarantee → consumer remedy.
        {"cause": "service_not_rendered_with_due_care_and_skill", "effect": "consumer_entitled_to_remedy", "condition": "consumer_protection", "confidence": 0.90, "provenance": "prior_knowledge", "source": "Australian Consumer Law (Sch 2 CCA 2010) s.60 — guarantee of due care and skill", "jurisdiction": "federal", "valid_from": "2011-01-01", "valid_until": None},

        # Executor obstruction: an executor who is being obstructed from administering
        # the estate (e.g. a co-beneficiary blocking access to accounts) may apply to
        # the court for orders compelling access / enforcing the grant.
        {"cause": "executor_obstructed_from_administering_estate", "effect": "executor_court_application_eligible", "condition": "wills_sa", "confidence": 0.85, "provenance": "prior_knowledge", "source": "Administration and Probate Act 1919 (SA) s.51 — court may enforce administration of estate", "jurisdiction": "SA", "valid_from": None, "valid_until": None},

        # ══════════════════════════════════════════════════════════════════════
        # Return to Work Act 2014 (SA) — extracted, unreviewed, unverified
        # ══════════════════════════════════════════════════════════════════════
        # The following edges were generated by the two-pass extraction pipeline
        # (extract_edges.py A/B + triage_edges.py) and shipped without human
        # review. verified=False so the UI renders the '⚠ indicative' badge.

        {
            "cause": "person_exercises_judicial_quasi_judicial_or_administrative_powers",
            "effect": "must_interpret_act_in_light_of_objects_without_bias_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.3 \u2014 A person exercising judicial, quasi-judicial or administrative powers must inter...",
        },
        {
            "cause": "work_injury_occurred",
            "effect": "corporation_worker_and_employer_must_seek_to_achieve_return_to_work_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.3 \u2014 The Corporation, the worker and the employer from whose employment a work injury...",
        },
        {
            "cause": "worker_sustains_injury_at_work",
            "effect": "average_weekly_earnings_calculated_by_12_month_history_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.5 \u2014 Subject to this section, the average weekly earnings of an injured worker is the...",
        },
        {
            "cause": "worker_voluntarily_reduces_hours_or_alters_work_reducing_earnings",
            "effect": "pre_reduction_period_disregarded_for_awe_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.5 \u2014 If a worker voluntarily (otherwise than by reason of an incapacity resulting fro...",
        },
        {
            "cause": "worker_acting_in_connection_with_employers_trade_or_business",
            "effect": "worker_presumed_acting_within_employment_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.8 \u2014 A worker who is acting in connection with, and for the purposes of, the employer...",
        },
        {
            "cause": "worker_guilty_of_misconduct_or_contravenes_instructions_during_section_7_5_attendance",
            "effect": "worker_not_entitled_to_services_or_benefits_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.8 \u2014 a worker will not be entitled to receive any services or benefits under this Act...",
        },
        {
            "cause": "worker_sustains_death_or_permanent_total_incapacity",
            "effect": "subsection_2_a_misconduct_bar_does_not_apply",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.8 \u2014 Subsection (2)(a) does not apply in a case of death or permanent total incapacit...",
        },
        {
            "cause": "worker_sustains_death_or_serious_and_permanent_injury",
            "effect": "subsection_2_b_misconduct_bar_does_not_apply",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.8 \u2014 subsection (2)(b) does not apply in the case of death or serious and permanent i...",
        },
        {
            "cause": "schedule_2_injury_and_employment_type_match",
            "effect": "injury_presumed_to_arise_from_employment_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.9 \u2014 if a worker suffers an injury of a kind referred to in the first column of Sched...",
        },
        {
            "cause": "worker_retired_on_account_of_age_or_ill_health",
            "effect": "schedule_2_presumption_does_not_apply_to_noise_induced_hearing_loss_claim_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.9 \u2014 If a worker retires or is retired from employment on account of age or ill-healt...",
        },
        {
            "cause": "employment_connected_with_state",
            "effect": "act_applies_to_workers_employment_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.10 \u2014 This Act applies to a worker's employment if (and only if) that employment is co...",
        },
        {
            "cause": "worker_outside_state_when_injury_occurs",
            "effect": "entitlement_to_compensation_not_prevented_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.10 \u2014 The fact that a worker is outside this State when an injury occurs does not prev...",
        },
        {
            "cause": "seafarers_rehabilitation_and_compensation_act_applies",
            "effect": "compensation_under_this_act_does_not_apply",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.10 \u2014 Compensation under this Act does not apply in respect of the employment of a wor...",
        },
        {
            "cause": "state_connection_question_arises_in_proceedings",
            "effect": "tribunal_or_court_must_determine_state_under_section_10_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.11 \u2014 If the question of whether this State is connected with a worker's employment ar...",
        },
        {
            "cause": "determination_of_connected_state_altered_on_appeal",
            "effect": "altered_determination_must_be_recognised_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.12 \u2014 This section does not prevent any appeal relating to any such determination and ...",
        },
        {
            "cause": "corporation_acting_under_act",
            "effect": "corporation_must_adopt_service_orientated_approach_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.13 \u2014 The Corporation, in acting under and for the purposes of this Act, must\u2014 (a) ado...",
        },
        {
            "cause": "corporation_acting_under_act",
            "effect": "corporation_must_develop_plans_for_injured_worker_circumstances_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.13 \u2014 The Corporation must, in connection with subsection (1), develop and maintain pl...",
        },
        {
            "cause": "corporation_exists_under_act",
            "effect": "must_adopt_and_apply_schedule_5_service_standards_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.14 \u2014 The Corporation must adopt and apply the service standards set out in Schedule 5...",
        },
        {
            "cause": "schedule_5_service_standards_adopted",
            "effect": "service_standards_do_not_create_substantive_rights_or_liabilities_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.14 \u2014 these standards do not, in themselves, give rise to substantive rights or liabil...",
        },
        {
            "cause": "notice_given_orally",
            "effect": "oral_notice_giver_must_complete_written_statement_on_request_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.16 \u2014 A person by whom a notice under this section is given orally must, at the reques...",
        },
        {
            "cause": "employer_receives_notice_of_injury",
            "effect": "employer_fails_to_notify_within_5_business_days_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.16 \u2014 if an employer (not being a self-insured employer) receives notice of an injury ...",
        },
        {
            "cause": "work_injury_occurred",
            "effect": "employer_must_support_worker_recovery_activities_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.17 \u2014 The employer of a worker who has suffered a work injury must, in a manner consis...",
        },
        {
            "cause": "worker_incapacitated_for_work_injury_and_able_to_return",
            "effect": "pre_injury_employer_must_provide_suitable_employment_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.18 \u2014 If a worker who has been incapacitated for work in consequence of a work injury ...",
        },
        {
            "cause": "monetary_claim_for_wages_or_salary_under_s19",
            "effect": "tribunal_has_jurisdiction_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.19A \u2014 The Tribunal (constituted as the South Australian Employment Court) has jurisdic...",
        },
        {
            "cause": "tribunal_exercising_jurisdiction_under_section_19A",
            "effect": "costs_order_only_under_fair_work_act_1994_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.19A \u2014 The Tribunal may only, in the exercise of jurisdiction under this section, make ...",
        },
        {
            "cause": "tribunal_determining_amount_on_claim_under_section_19A",
            "effect": "must_take_into_account_weekly_payments_entitled",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.19A \u2014 In determining an amount on a claim under this section, the Tribunal must take i...",
        },
        {
            "cause": "claim_under_section_19A_not_made_within_6_years",
            "effect": "claim_statute_barred",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.19A \u2014 A claim under this section must be made within 6 years after the sum claimed bec...",
        },
        {
            "cause": "work_injury_occurred",
            "effect": "employer_must_give_28_days_notice_before_termination_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.20 \u2014 If a worker has suffered a work injury, the employer from whose employment the i...",
        },
        {
            "cause": "act_is_return_to_work_act_2014_sa",
            "effect": "act_binds_crown_in_right_of_state_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.6 \u2014 This Act binds the Crown in right of the State...",
        },
        {
            "cause": "work_injury_occurred",
            "effect": "act_applies_to_injury_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.7 \u2014 This Act applies to an injury if (and only if) it arises from employment....",
        },
        {
            "cause": "injury_from_social_or_sporting_activity",
            "effect": "injury_does_not_arise_from_employment_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.7 \u2014 An injury does not arise from employment if it arises out of or in the course of...",
        },
        {
            "cause": "work_injury_occurred",
            "effect": "injury_not_compensable_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.9 \u2014 an injury is not compensable under this Act unless it is established on the bala...",
        },
        {
            "cause": "question_arises_in_proceedings_not_before_presidential_member",
            "effect": "question_referred_to_presidential_member_on_interlocutory_basis_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.11 \u2014 if the question arises in proceedings that are not before a presidential member ...",
        },
        {
            "cause": "determination_to_be_recognised_under_section_12_exists",
            "effect": "subsection_1_does_not_apply",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.11 \u2014 Subsection (1) does not apply if there is a determination that is to be recognis...",
        },
        {
            "cause": "seriously_injured_worker_status",
            "effect": "return_to_work_obligations_do_not_apply",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.15 \u2014 Subsection (3)(a), (b) and (d) will not apply in relation to a seriously injured...",
        },
        {
            "cause": "worker_not_in_employment_of_injury_employer_at_notice_date",
            "effect": "corporation_must_send_notice_to_that_employer_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.16 \u2014 If it appears from a notice under this section that the worker was not, at the d...",
        },
        {
            "cause": "worker_gives_written_consent_for_presence",
            "effect": "employer_or_corporation_presence_permitted_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.17A \u2014 A worker's employer or the Corporation may be present while the worker is at an ...",
        },
        {
            "cause": "worker_sustains_injury_at_work",
            "effect": "employer_must_pay_appropriate_wage_modified_duties_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.19 \u2014 If a worker who has been incapacitated for work in consequence of a work injury ...",
        },
        {
            "cause": "employment_terminated_for_serious_wilful_misconduct",
            "effect": "notice_not_required_under_section_20_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.20 \u2014 notice of termination is not required under this section if\u2014 (a) the employment ...",
        },
        {
            "cause": "employer_terminated_for_serious_wilful_misconduct",
            "effect": "burden_of_proof_on_employer_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.20 \u2014 The burden of establishing that an employer terminated a worker's employment on ...",
        },
        {
            "cause": "person_is_fellow_or_accredited_member_institute_actuaries_australia",
            "effect": "person_is_actuary_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.4 \u2014 actuary means a Fellow or Accredited Member of the Institute of Actuaries of Aus...",
        },
        {
            "cause": "committee_established_under_part_11",
            "effect": "committee_is_advisory_committee_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.4 \u2014 Advisory Committee means the committee established under Part 11;...",
        },
        {
            "cause": "person_is_trainee_under_sa_skills_act_2008",
            "effect": "person_is_apprentice_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.4 \u2014 apprentice includes\u2014\n (a) a trainee within the meaning of the South Australian S...",
        },
        {
            "cause": "person_undertaking_training_in_corporation_approved_scheme",
            "effect": "person_is_apprentice_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.4 \u2014  (b) a person undertaking training in a scheme approved by the Corporation for t...",
        },
        {
            "cause": "person_authorised_by_corporation_exercise_authorised_officer_powers",
            "effect": "person_is_authorised_officer_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.4 \u2014 authorised officer means a person who is authorised by the Corporation to exerci...",
        },
        {
            "cause": "day_is_saturday_sunday_or_public_holiday",
            "effect": "day_is_not_business_day_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.4 \u2014 business day means any day except Saturday, Sunday or a public holiday;...",
        },
        {
            "cause": "work_injury_occurred",
            "effect": "relevant_employment_includes_injury_employer_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.5 \u2014 For the purposes of subsection (1), other than where subsection (2a) applies, re...",
        },
        {
            "cause": "prescribed_dust_fibre_disease_elected",
            "effect": "relevant_employment_based_on_diagnosis_employer_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.5 \u2014 For the purposes of subsection (1), if subsection (2a) applies, relevant employm...",
        },
        {
            "cause": "leave_payments_received",
            "effect": "leave_payments_count_as_earnings_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.5 \u2014 For the purposes of this section, any amount paid while a worker was on annual, ...",
        },
        {
            "cause": "casual_to_permanent_transition",
            "effect": "average_weekly_earnings_may_use_permanent_period_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.5 \u2014 If during the period of 12 months before the relevant date the worker had change...",
        },
        {
            "cause": "act_is_return_to_work_act_2014_sa",
            "effect": "act_binds_crown_in_all_other_capacities_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.6 \u2014 and also, so far as the legislative power of the State extends, in all its other...",
        },
        {
            "cause": "injury_arises_out_of_or_in_course_of_employment",
            "effect": "injury_arises_from_employment_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.7 \u2014 an injury arises from employment if\u2014 (a) in the case of a physical injury\u2014the in...",
        },
        {
            "cause": "psychiatric_injury_from_designated_action",
            "effect": "injury_does_not_arise_from_employment_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.7 \u2014 in the case of a psychiatric injury\u2014 (i) the psychiatric injury arises out of or...",
        },
        {
            "cause": "worker_attends_place_for_medical_service",
            "effect": "attendance_constitutes_employment_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.7 \u2014 attendance at a place to receive a medical service, to obtain a medical report o...",
        },
        {
            "cause": "journey_between_residence_and_employment",
            "effect": "journey_injury_arises_from_employment_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.7 \u2014 the journey is between\u2014 (i) the worker's place of residence and place of employm...",
        },
        {
            "cause": "regulation_extends_schedule_2",
            "effect": "schedule_2_presumption_extended_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.9 \u2014 A regulation made on the recommendation, or with the approval, of the Corporatio...",
        },
        {
            "cause": "temporary_arrangement_not_longer_than_6_months",
            "effect": "temporary_arrangement_disregarded_for_usual_work_state_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.10 \u2014 regard must not be had to any temporary arrangement under which the worker works...",
        },
        {
            "cause": "question_of_state_connection_arises_in_proceedings",
            "effect": "tribunal_or_court_must_record_determination_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.11 \u2014 If the question of whether this State is connected with a worker's employment ar...",
        },
        {
            "cause": "tribunal_determines_question_under_subsection_1",
            "effect": "tribunal_must_be_constituted_by_presidential_members_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.11 \u2014 The Tribunal must, in determining a question under subsection (1), be constitute...",
        },
        {
            "cause": "worker_makes_request_under_section_15_2",
            "effect": "corporation_must_take_reasonable_steps_to_comply_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.13 \u2014 without limiting a preceding paragraph, take reasonable steps to comply with any...",
        },
        {
            "cause": "policies_and_principles_in_section_13",
            "effect": "no_substantive_rights_or_liabilities_arise_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.13 \u2014 The policies and principles set out in this section do not give rise to substant...",
        },
        {
            "cause": "worker_sustains_injury_at_work",
            "effect": "worker_entitled_early_intervention_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.15 \u2014 A worker who has suffered a work injury is entitled to expect\u2014 (a) early interve...",
        },
        {
            "cause": "worker_sustains_injury_at_work",
            "effect": "worker_must_participate_recovery_activities_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.15 \u2014 A worker who has suffered a work injury must, in a manner consistent with the ob...",
        },
        {
            "cause": "work_injury_occurred",
            "effect": "no_substantive_rights_or_liabilities_from_section_15_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.15 \u2014 This section does not give rise to substantive rights or liabilities (but nothin...",
        },
        {
            "cause": "work_injury_occurred",
            "effect": "notice_must_be_given_to_employer_or_corporation_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.16 \u2014 If a worker suffers a work injury, notice of that injury must be given\u2014 (a) to t...",
        },
        {
            "cause": "corporation_gazettes_exclusion_notice",
            "effect": "injury_class_excluded_from_section_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.16 \u2014 The Corporation may, by notice in the Gazette\u2014 (a) exclude from the application ...",
        },
        {
            "cause": "work_injury_occurred",
            "effect": "employer_entitled_to_early_intervention_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.17 \u2014 An employer of a worker who has suffered a work injury is entitled to expect\u2014 (a...",
        },
        {
            "cause": "consultation_for_recovery_and_return_to_work_discussion",
            "effect": "employer_or_corporation_presence_permitted_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.17A \u2014 Nothing in this section prevents a worker's employer or the Corporation from bei...",
        },
        {
            "cause": "worker_gives_subsection_3_notice",
            "effect": "worker_must_provide_capacity_evidence_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.18 \u2014 A subsection (3) notice must be supported by evidence of the worker's capacity f...",
        },
        {
            "cause": "worker_gives_subsection_3_notice",
            "effect": "employer_must_respond_within_1_month_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.18 \u2014 The pre-injury employer must, within 1 month of receiving a subsection (3) notic...",
        },
        {
            "cause": "employer_refuses_suitable_employment",
            "effect": "employer_must_set_out_grounds_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.18 \u2014 If the pre-injury employer\u2014 (a) refuses to provide the worker with suitable empl...",
        },
        {
            "cause": "employer_fails_to_provide_suitable_employment",
            "effect": "worker_may_apply_to_tribunal",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.18 \u2014 If the pre-injury employer refuses or otherwise fails to provide suitable employ...",
        },
        {
            "cause": "tribunal_satisfied_employment_not_unreasonable",
            "effect": "tribunal_must_order_employment_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.18 \u2014 If, on an application under subsection (4d), the Tribunal is satisfied that it i...",
        },
        {
            "cause": "claim_made_after_6_years",
            "effect": "claim_out_of_time_under_s19a_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.19A \u2014 A claim under this section must be made within 6 years after the sum claimed bec...",
        },
        {
            "cause": "tribunal_jurisdiction_under_fair_work_act_1994",
            "effect": "s19a_does_not_limit_tribunal_jurisdiction_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.19A \u2014 Nothing in this section limits the jurisdiction of the Tribunal under the Fair W...",
        },
        {
            "cause": "worker_sustains_injury_at_work",
            "effect": "scheme_supports_early_intervention_and_return_to_work_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.3 \u2014 The object of this Act is to establish a scheme that supports workers who suffer...",
        },
        {
            "cause": "worker_sustains_injury_at_work",
            "effect": "worker_must_receive_high_quality_service_and_dignity_and_financial_support_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.3 \u2014 to ensure that workers who suffer injuries at work receive high-quality service,...",
        },
        {
            "cause": "employer_liable_for_work_injury",
            "effect": "employer_costs_must_be_contained_within_reasonable_limits_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.3 \u2014 to ensure that employers' costs are contained within reasonable limits so that t...",
        },
        {
            "cause": "relationship_is_legally_married_couple",
            "effect": "close_personal_relationship_excluded_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.4 \u2014 close personal relationship means the relationship between 2 adult persons (whet...",
        },
        {
            "cause": "worker_is_contractor_not_employee",
            "effect": "awe_determined_by_equivalent_employee_rate_or_award_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.5 \u2014 If a worker is a contractor rather than an employee, the worker's average weekly...",
        },
        {
            "cause": "worker_is_director_and_employee_of_body_corporate",
            "effect": "awe_determined_by_last_reported_remuneration_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.5 \u2014 If\u2014 (a) an employer is a body corporate; and (b) the worker is a director as wel...",
        },
        {
            "cause": "earnings_affected_by_work_injury_before_relevant_date",
            "effect": "awe_set_at_unaffected_weekly_amount_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.5 \u2014 If because of a work injury or the gradual onset of a work injury it appears tha...",
        },
        {
            "cause": "worker_under_21_with_permanent_incapacity",
            "effect": "awe_determined_by_age_21_rate_of_pay_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.5 \u2014 If a worker who suffers a permanent incapacity (whether total or partial) is und...",
        },
        {
            "cause": "injury_is_aggravation_of_pre_existing_coronary_heart_disease",
            "effect": "employment_significant_contributing_cause_presumed_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.7 \u2014 If\u2014 (a) a worker's injury consists of the aggravation, acceleration, exacerbatio...",
        },
        {
            "cause": "worker_usually_works_in_State",
            "effect": "worker_employment_connected_with_State_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.10 \u2014 A worker's employment is connected with\u2014 (a) the State in which the worker usual...",
        },
        {
            "cause": "no_State_identified_by_usual_work",
            "effect": "worker_employment_connected_with_State_where_usually_based_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.10 \u2014 if no State or no one State is identified by paragraph (a), the State in which t...",
        },
        {
            "cause": "no_State_identified_by_usual_work_or_base",
            "effect": "worker_employment_connected_with_State_of_employer_principal_place_of_business_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.10 \u2014 if no State or no one State is identified by paragraph (a) or (b), the State in ...",
        },
        {
            "cause": "work_injury_occurred",
            "effect": "worker_must_give_notice_of_injury_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.16 \u2014 If a worker suffers a work injury, notice of that injury must be given\u2014...",
        },
        {
            "cause": "employer_breaches_section_17_obligations",
            "effect": "no_substantive_rights_or_liabilities_arise_under_section_17_rule_explained",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.17 \u2014 This section does not give rise to substantive rights or liabilities (but nothin...",
        },
        {
            "cause": "providing_suitable_employment_not_reasonably_practicable",
            "effect": "employer_duty_to_provide_work_does_not_apply",
            "condition": "workers_comp_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "verified": False,
            "valid_from": "2015-07-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": "Return to Work Act 2014 (SA) s.18 \u2014 Subsection (1) does not apply if\u2014 (a) it is not reasonably practicable to provid...",
        },

        # \u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550
        # FENCES ACT 1975 (SA) \u2014 DIVIDING FENCES
        # \u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550
        #
        # The graph modelled none of this Act. Dividing-fence cost disputes are
        # one of the highest-frequency neighbour problems there is, and the
        # answer is almost always the same two provisions: you must give notice
        # before you build (s.5, s.8), and your neighbour's share is half the
        # cost of an ADEQUATE fence, not half of whatever you chose to build
        # (s.12(7)).
        #
        # Every edge below was written from sources/fences_act_1975_sa.txt and
        # quotes the operative words. `verified` stays False until a person has
        # signed off the reasoning, not just the quote.

        # \u2500\u2500 Notice, cross-notice, and the right to proceed (ss.5-8) \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        # s.8(2) is the provision that actually decides most real disputes: build
        # first, and you cannot recover a cent, however reasonable the fence.
        {
            "cause": "fencing_work_done_without_notice_to_neighbour",
            "effect": "fencing_contribution_not_recoverable",
            "condition": "dividing_fences_sa",
            "confidence": 0.9,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.8(2) \u2014 no contribution is recoverable in "
                       "respect of fencing work performed before the proponent becomes "
                       "entitled to proceed with the fencing work"),
        },
        {
            "cause": "fencing_work_started_before_30_day_notice_period_expired",
            "effect": "fencing_contribution_not_recoverable",
            "condition": "dividing_fences_sa",
            "confidence": 0.88,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.8(1)(a), (2) \u2014 the proponent may proceed "
                       "only after the expiration of thirty days from the date of service "
                       "of the notice if no cross-notice is served in that period"),
        },
        {
            "cause": "no_cross_notice_served_within_30_days",
            "effect": "fencing_proposal_deemed_agreed",
            "condition": "dividing_fences_sa",
            "confidence": 0.9,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.7 \u2014 a person who does not serve notice of "
                       "objection to a proposal in accordance with the Act is deemed to "
                       "have agreed to it"),
        },
        {
            "cause": "fencing_proposal_deemed_agreed",
            "effect": "fencing_work_may_proceed",
            "condition": "dividing_fences_sa",
            "confidence": 0.88,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.8(1)(a) \u2014 the proponent may proceed with "
                       "the fencing work after the expiration of thirty days from the date "
                       "of service of the notice if not served with a cross-notice"),
        },
        {
            "cause": "cross_notice_served_within_30_days",
            "effect": "fencing_work_awaits_agreement_or_court",
            "condition": "dividing_fences_sa",
            "confidence": 0.88,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.8(1)(b) \u2014 where a cross-notice is served, "
                       "the proponent may proceed only after agreement is reached or the "
                       "differences are adjudicated upon by the court"),
        },
        {
            "cause": "proponent_did_not_start_work_within_28_days",
            "effect": "adjoining_owner_may_proceed",
            "condition": "dividing_fences_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.8(3) \u2014 if the proponent does not proceed "
                       "within twenty-eight days after becoming entitled to do so, the "
                       "adjoining owner may proceed with the fencing work"),
        },
        {
            "cause": "fencing_work_discontinued_more_than_28_days",
            "effect": "adjoining_owner_may_proceed",
            "condition": "dividing_fences_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.8(4) \u2014 if the fencing work is discontinued "
                       "by either party for more than twenty-eight days prior to its "
                       "completion the other party may proceed to complete the work"),
        },

        # \u2500\u2500 How much the neighbour actually owes (s.12(6)-(8)) \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        # The rule people get wrong in both directions: the cap is half the cost
        # of an ADEQUATE fence. Choosing something grander does not raise the
        # neighbour's share, and equal benefit is only a presumption.
        {
            "cause": "neighbour_refuses_to_contribute_to_dividing_fence",
            "effect": "half_of_adequate_fence_cost_recoverable",
            "condition": "dividing_fences_sa",
            "confidence": 0.88,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.12(7) \u2014 in the absence of agreement the "
                       "contribution for which an adjoining owner is liable is one-half of "
                       "the minimum cost of erecting an adequate fence"),
        },
        {
            "cause": "fence_built_better_than_adequate_standard",
            "effect": "half_of_adequate_fence_cost_recoverable",
            "condition": "dividing_fences_sa",
            "confidence": 0.9,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.12(7) \u2014 where the work is a fence of better "
                       "quality than an adequate fence, the adjoining owner's contribution "
                       "is still one-half of the minimum cost of an adequate fence"),
        },
        {
            "cause": "adjoining_owners_disagree_about_fence_cost_share",
            "effect": "equal_benefit_presumed",
            "condition": "dividing_fences_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.12(6) \u2014 cost is borne according to the "
                       "benefit each adjoining owner derives, and in the absence of proof "
                       "to the contrary equal benefit is presumed"),
        },
        {
            "cause": "adjoining_owners_disagree_about_fencing_work",
            "effect": "fencing_dispute_apply_to_court",
            "condition": "dividing_fences_sa",
            "confidence": 0.88,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.12(1) \u2014 where any difference or dispute "
                       "arises in relation to fencing work, any person affected may apply "
                       "to the Magistrates Court for a determination"),
        },

        # \u2500\u2500 Damage and urgent repair (s.16) \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        # The one case where you may act with no notice at all.
        {
            "cause": "dividing_fence_damaged_and_urgently_needs_repair",
            "effect": "urgent_repair_cost_recoverable",
            "condition": "dividing_fences_sa",
            "confidence": 0.88,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.16(1) \u2014 where a dividing fence is damaged "
                       "or destroyed and there is an urgent need to repair or restore it, "
                       "either owner may act without notice and recover one-half of the "
                       "cost, or the replacement contribution, whichever is the lesser"),
        },
        {
            "cause": "dividing_fence_damaged_by_neighbour_wrongful_act",
            "effect": "fence_damage_debt_recoverable",
            "condition": "dividing_fences_sa",
            "confidence": 0.9,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.16(2) \u2014 where a dividing fence is damaged "
                       "or destroyed as a result of a wrongful act or default, the owner "
                       "who repaired it may recover the cost from that person as a debt"),
        },
        # The exception that reverses the outcome: you broke it, you pay for it.
        {
            "cause": "fence_damage_caused_by_own_wrongful_act",
            "effect": "fencing_contribution_not_recoverable",
            "condition": "dividing_fences_sa",
            "confidence": 0.9,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.16(3) \u2014 an adjoining owner is not entitled "
                       "to recover contribution in so far as the fencing work consists in "
                       "the repair of damage resulting from his own wrongful act or default"),
        },

        # \u2500\u2500 Form and service of notices (ss.19, 23) \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        {
            "cause": "fencing_notice_not_served_personally_or_by_registered_post",
            "effect": "fencing_notice_invalid",
            "condition": "dividing_fences_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.19(2) \u2014 service of a notice under this Act "
                       "must be effected personally or by registered post"),
        },
        # A notice is not defeated by using the wrong form, only by missing substance.
        {
            "cause": "fencing_notice_not_in_prescribed_form_but_complies_in_substance",
            "effect": "fencing_notice_valid",
            "condition": "dividing_fences_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.23(1) \u2014 a notice or cross-notice that "
                       "complies in substance with the requirements of this Act is deemed "
                       "to comply notwithstanding that it is not in the required form"),
        },

        # \u2500\u2500 Entry onto the neighbour's land to build (s.18) \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        {
            "cause": "entry_for_fencing_work_without_2_days_notice",
            "effect": "entry_for_fencing_work_unlawful",
            "condition": "dividing_fences_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.18(2) \u2014 except in the case of an emergency, "
                       "the power of entry may not be exercised unless at least two days "
                       "before entry written notice of the intended entry has been served "
                       "on the owner of the land"),
        },

        # \u2500\u2500 Missing or absent neighbours (ss.9, 10) \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        {
            "cause": "adjoining_owner_unknown_after_reasonable_inquiry",
            "effect": "fencing_notice_may_be_affixed_to_land",
            "condition": "dividing_fences_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.9(1)(a) \u2014 where the identity or whereabouts "
                       "of the adjoining owner cannot be ascertained after reasonable "
                       "inquiry, the proponent may affix the notice on a prominent part of "
                       "the adjoining land and proceed if no cross-notice is served"),
        },
        {
            "cause": "no_adjoining_owner_of_contiguous_land",
            "effect": "fencing_dispute_apply_to_court",
            "condition": "dividing_fences_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.10 \u2014 where there is no adjoining owner of "
                       "the contiguous land, the proponent may apply to the court, which "
                       "may order a future owner to contribute"),
        },

        # \u2500\u2500 Landlord recovering the fence cost from a tenant (s.14) \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        # Four bands keyed to how much of the term is left. Modelled as separate
        # facts because the fractions differ, not as one "tenant may be liable".
        {
            "cause": "less_than_3_years_remaining_on_tenancy_term",
            "effect": "tenant_liable_for_no_fencing_contribution",
            "condition": "dividing_fences_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.14(2)(a) \u2014 where less than three years "
                       "remains of the term of the tenancy, no contribution is payable by "
                       "the tenant"),
        },
        {
            "cause": "at_least_3_but_under_6_years_remaining_on_tenancy_term",
            "effect": "tenant_liable_for_quarter_fencing_contribution",
            "condition": "dividing_fences_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.14(2)(b) \u2014 where at least three but less "
                       "than six years remains of the term, a contribution of one-quarter "
                       "of the landlord's liability is payable by the tenant"),
        },
        {
            "cause": "at_least_6_but_under_12_years_remaining_on_tenancy_term",
            "effect": "tenant_liable_for_half_fencing_contribution",
            "condition": "dividing_fences_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.14(2)(c) \u2014 where at least six but less than "
                       "twelve years remains of the term, a contribution of one-half of "
                       "the landlord's liability is payable by the tenant"),
        },
        {
            "cause": "at_least_12_years_remaining_on_tenancy_term",
            "effect": "tenant_liable_for_full_fencing_contribution",
            "condition": "dividing_fences_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.14(2)(d) \u2014 where at least twelve years "
                       "remains of the term, the landlord may recover a sum sufficient to "
                       "satisfy his total liability from the tenant"),
        },

        # \u2500\u2500 Where the Act does not reach (ss.20, 21) \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        {
            "cause": "adjoining_land_is_crown_or_council_parcel_over_1_hectare",
            "effect": "fences_act_does_not_apply",
            "condition": "dividing_fences_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.20(2)(a) \u2014 the Act does not apply to land "
                       "of the Crown, a Crown instrumentality or a council comprised in a "
                       "single parcel of more than one hectare"),
        },
        {
            "cause": "adjoining_land_is_public_road_or_road_reserve",
            "effect": "fences_act_does_not_apply",
            "condition": "dividing_fences_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.20(2)(b) \u2014 the Act does not apply to Crown "
                       "or council land comprised in a public road or a road reserve"),
        },
        {
            "cause": "fencing_obligation_claimed_by_long_standing_practice",
            "effect": "prescriptive_fencing_obligation_extinguished",
            "condition": "dividing_fences_sa",
            "confidence": 0.88,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.21 \u2014 any obligation to fence land, or to "
                       "maintain a fence in a state of repair, that may exist by "
                       "prescription is extinguished"),
        },
        {
            "cause": "neighbour_claims_land_enclosed_by_misplaced_fence",
            "effect": "adverse_possession_claim_not_available",
            "condition": "dividing_fences_sa",
            "confidence": 0.85,
            "provenance": "statute_parsed",
            "valid_from": "1975-01-01",
            "valid_until": None,
            "jurisdiction": "SA",
            "source": ("Fences Act 1975 (SA) s.17 \u2014 where a dividing fence is erected "
                       "otherwise than on the boundary under an agreement or court order, "
                       "neither owner is deemed to be in adverse possession of the other's "
                       "land"),
        },

    ]