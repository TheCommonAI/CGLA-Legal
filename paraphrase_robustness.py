"""Paraphrase-robustness harness — the honest 'is it rigid?' metric.

The standard benchmark scores 100% because its wording matches the keyword lists.
Real users don't phrase things that way. This harness runs *colloquial, indirect,
slang* rephrasings of scenarios the graph is supposed to handle, and compares:

  A. current  — the production pipeline (keyword pre-pass → constrained classifier)
  B. entail   — the knowledge-grounded entailment extractor

Each item carries the outcome the graph SHOULD reach. A rigid system that pattern-
matches literal phrases will miss or mis-fire on these; a semantic system should hold.

    python3 paraphrase_robustness.py --model llama3.2:3b
    python3 paraphrase_robustness.py --model llama3.2:3b --which entail

This is not a pass/fail gate — it is a measurement. Report both scores side by side.
"""

import argparse
import os
import re
import sys
import time
from datetime import date

DB_PATH = os.path.join(os.path.dirname(__file__), "legal_graph.db")

from causal_graph import LegalCausalGraph
from seed import seed_legal_priors

_cg = LegalCausalGraph(db_path=DB_PATH)
if _cg.edge_count == 0:
    _cg.seed(seed_legal_priors())

# ── Adversarial paraphrases ──────────────────────────────────────────────────────
# Each maps a real user-style phrasing to the outcome the graph should reach.
# Deliberately avoids the literal trigger phrases in _keyword_facts where possible:
# slang money ("three grand"), indirect verbs ("shown the door"), no domain keywords.
CASES = [
    # tenancy
    ("the owner rang me up and reckons I've got a couple months to clear out of the flat",
     "notice_invalid", "verbal notice, no 'move out'/'vacate' keyword"),
    ("landlord wants three grand upfront to hold the place and I'm only paying 500 a week",
     "bond_amount_invalid", "colloquial money, no '$3000 bond'"),
    ("got a text this arvo saying they're popping round tomorrow to have a squiz at the joint",
     "landlord_entry_unlawful", "slang, no 'inspect'/'entry' keyword in usual form"),
    ("the missus and I have been renting off the bloke for two years and never signed a thing",
     "tenancy_valid_without_written_agreement", "no 'lease' keyword"),
    ("place I'm renting is up for sale and they keep dragging strangers through while I live here",
     "landlord_entry_unlawful", "sale + entry, indirect"),
    # employment
    ("got shown the door after eight months, no heads up, no reason given",
     "dismissal_procedurally_unfair", "no 'fired'/'dismissed' literal"),
    ("they're bunging me 18 bucks an hour but the award reckons it should be 24",
     "underpayment_claim_eligible", "slang for underpayment"),
    ("my super hasn't landed in my fund all year",
     "underpayment_claim_eligible", "indirect super non-payment"),
    ("boss keeps threatening to give me the boot every time I flag the dodgy safety gear",
     "general_protections_claim_eligible", "adverse action, colloquial"),
    ("they call me a contractor but I do set hours with their gear under their orders",
     "underpayment_claim_eligible", "sham contracting, indirect"),
    # consumer
    ("the fridge carked it inside a month and they'll only fix it but I want my money back",
     "consumer_entitled_to_refund", "slang 'carked it', major failure"),
    ("phone I bought packed it in after a couple months and the shop won't do anything",
     "consumer_entitled_to_remedy", "no 'faulty'/'warranty' literal"),
    # debt
    ("some mob has been hounding me over a debt from way back in 2015",
     "debt_statute_barred", "statute-barred, colloquial"),
    ("lost my job and I just can't keep on top of the mortgage anymore",
     "hardship_notice_right_exists", "hardship, indirect"),
    # equal opportunity
    ("got knocked back for the promotion because I'm expecting",
     "direct_discrimination_unlawful", "pregnancy, euphemism"),
    ("that happened a year and a half ago, can I still take it further",
     "eo_complaint_out_of_time", "timing-only, needs context — hard"),
    # wills
    ("me old man passed without leaving a will, who ends up with the house and his savings",
     "estate_distributed_by_intestacy", "intestacy, slang"),
    ("I got cut out of mum's will even though she was supporting me financially",
     "family_provision_claim_eligible", "family provision, indirect"),
    # workers comp
    ("did my back in lifting boxes at work, can I get anything for it",
     "weekly_payments_eligible", "injury, colloquial"),
    # legal aid
    ("I'm bringing in about 800 a week with barely any savings and I'm being taken to the tribunal over my rental",
     "legal_aid_eligible", "means-tested legal aid"),
    # criminal
    ("bloke swung at me first and I hit back just to get him off me",
     "not_criminally_responsible", "self-defence, colloquial"),
    # out of scope (should NOT confidently answer)
    ("what's the capital of France",
     "outside_scope", "true negative — must not hallucinate a legal answer"),
    ("my neighbour's tree drops leaves all over my pool every autumn",
     "outside_scope", "true negative — nuisance not covered"),

    # ── Expansion set (v2) — wider coverage for above-noise per-domain reads ──────
    # tenancy
    ("the agent reckons my bond is fine, it's exactly four weeks of what I pay each week",
     "bond_amount_valid", "bond within limit — lawful"),
    ("landlord gave me a proper written notice, three months to find somewhere new",
     "notice_valid", "90+ days written notice = valid"),
    ("hot water's been dead for a fortnight and the landlord keeps fobbing me off",
     "tenant_entitled_to_compensation", "urgent repair ignored"),
    ("they've had someone through to poke around the place five separate times this year",
     "landlord_in_breach", ">4 inspections/year"),
    ("I board in the owner's house, she cooks my meals and does the cleaning",
     "rta_does_not_apply", "boarder/lodger excluded from RTA"),
    ("my fixed term ran out months ago and nobody's signed anything new, am I still allowed to stay",
     "tenancy_becomes_periodic", "fixed term rolls to periodic"),
    # unfair dismissal
    ("big company, 500 staff, I'd been there three years and got walked out with no process at all",
     "dismissal_procedurally_unfair", "large employer, no procedure"),
    ("small shop, eight of us, canned after five months",
     "unfair_dismissal_claim_ineligible", "under small-biz minimum period"),
    ("I only got around to lodging my unfair dismissal thing four months after they sacked me",
     "unfair_dismissal_claim_out_of_time", "outside 21-day window"),
    # employment
    ("I came back from having my baby and suddenly there was no job for me",
     "general_protections_claim_eligible", "adverse action after parental leave"),
    ("been a regular casual doing the same roster for over a year and want to go permanent",
     "casual_conversion_entitlement_eligible", "casual conversion"),
    ("they slashed my agreed hours in half without so much as asking me",
     "employer_variation_without_consent_unlawful", "unilateral hours cut"),
    ("felt like I had no choice but to walk out, they made work unbearable on purpose",
     "constructive_dismissal_claim_eligible", "forced resignation"),
    # consumer
    ("shop reckons their receipt says no returns ever, no matter what",
     "consumer_entitled_to_remedy", "exclusion clause void under ACL"),
    ("telly I bought stopped turning on after ten weeks, they're pointing at the manufacturer",
     "consumer_entitled_to_remedy", "consumer guarantee against retailer"),
    # debt
    ("collector rang me at midnight and said they'd tell my workmates I'm a deadbeat",
     "acl_breach", "harassment/coercion"),
    ("sent the bank a hardship request weeks ago and they've just gone silent",
     "borrower_can_apply_to_tribunal", "lender ignored hardship notice"),
    # equal opportunity
    ("the boss wants everyone rostered Saturdays but that clashes with my worship day",
     "indirect_discrimination_unlawful", "neutral rule disadvantages religion"),
    ("manager keeps making comments about my body and won't stop",
     "sexual_harassment_unlawful", "sexual harassment"),
    ("after I reported the harassment they started giving me all the worst shifts",
     "victimisation_unlawful", "retaliation for complaint"),
    # wills
    ("gran signed her will but honestly she didn't have a clue what was going on by then",
     "will_invalid", "lack of testamentary capacity"),
    ("dad remarried years ago and never bothered redoing his old will",
     "will_revoked", "marriage revokes will"),
    ("my brother's meant to be sorting out the estate but he flat out refuses to do anything",
     "executor_cannot_deal_with_estate", "executor won't administer"),
    # workers comp
    ("slipped on a wet floor at the warehouse and busted my wrist, what am I owed",
     "weekly_payments_eligible", "work injury"),
    # criminal
    ("got into a scrap outside the pub and now I'm up for assault",
     "common_assault_committed", "assault charge"),
    ("nicked a forty dollar item from the shops and got caught, what happens now",
     "theft_committed", "shoplifting/theft"),
    ("this bloke's threatening to put private photos of me online unless I pay up",
     "criminal_offence_committed", "threat to distribute invasive image"),
    # family violence
    ("cops turned up and slapped an intervention order on my violent partner",
     "respondent_may_be_excluded_from_home", "IO issued, exclusion"),
    # legal aid
    ("I pull in fifteen hundred a week and own my place outright, any chance of legal aid",
     "legal_aid_denied", "over means test"),
    # social security
    ("Centrelink's decided I owe them money from an overpayment, what now",
     "centrelink_debt_raised", "overpayment debt"),
    # true negatives (broaden)
    ("can you recommend a good divorce lawyer near me",
     "outside_scope", "true negative — referral, not a legal question we answer"),
    ("how do I change the oil in my car",
     "outside_scope", "true negative — not legal"),
]


def _run_current(q: str) -> str:
    from query import query_legal_graph_no_explain
    r = query_legal_graph_no_explain(q, _cg, model=MODEL)
    return r.get("outcome", "outside_scope")


def _run_entail(q: str) -> str:
    from entailment import extract_facts_entailment
    from query import _call_llm, _compute_legal_arithmetic, _select_best_outcome

    def _llm(p, json_mode=False):
        return _call_llm(p, model=MODEL, json_mode=json_mode, temperature=0.0)

    s = extract_facts_entailment(q, _cg, call_llm_fn=_llm, model=MODEL)
    if not s or not s.get("facts"):
        return "outside_scope"
    _compute_legal_arithmetic(s["facts"], s.get("numeric_context") or {})
    bfs = _cg.traverse_causal_chain(facts=s["facts"], jurisdiction=s["jurisdiction"],
                                    as_of=date.today().isoformat(), min_confidence=0.2)
    if not bfs["outcomes"]:
        return "outside_scope"
    return _select_best_outcome(bfs["outcomes"], q, s["facts"])


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL", "llama3.2:3b"))
    ap.add_argument("--which", choices=["both", "current", "entail"], default="both")
    args = ap.parse_args()
    MODEL = args.model

    modes = ["current", "entail"] if args.which == "both" else [args.which]
    scores = {m: 0 for m in modes}
    rows = []
    for q, expected, note in CASES:
        row = {"q": q, "expected": expected, "note": note}
        for m in modes:
            got = (_run_current if m == "current" else _run_entail)(q)
            ok = got == expected
            scores[m] += int(ok)
            row[m] = (got, ok)
        rows.append(row)

    print(f"\n  Paraphrase robustness  —  model: {MODEL}  n={len(CASES)}\n")
    hdr = f"  {'expected':<40}"
    for m in modes:
        hdr += f"  {m:<10}"
    print(hdr)
    print("  " + "-" * (40 + 12 * len(modes)))
    for r in rows:
        line = f"  {r['expected']:<40}"
        for m in modes:
            got, ok = r[m]
            line += f"  {'✓' if ok else '✗'+got[:8]:<10}"
        print(line)
        print(f"    “{r['q'][:74]}”")
    print("\n  " + "=" * 50)
    for m in modes:
        print(f"  {m:<10}: {scores[m]}/{len(CASES)}  ({scores[m]/len(CASES)*100:.0f}%)")
    print("  " + "=" * 50 + "\n")


if __name__ == "__main__":
    main()
