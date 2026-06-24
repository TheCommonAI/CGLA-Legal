"""Graph expansion script — uses Claude Haiku to generate new legal edges.

For each topic in TOPICS, calls the LLM to produce structured causal edges
covering that legal area, then bulk-inserts them into the graph.

One full run typically adds 400-600 new edges across 40+ topics.

Usage:
  python3 expand.py                          # expand all topics
  python3 expand.py --topic "sa_repairs"     # expand one topic by key
  python3 expand.py --list                   # print available topic keys
  python3 expand.py --dry-run                # print edges, do not save
  python3 expand.py --stats                  # print graph stats and exit
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from causal_graph import LegalCausalGraph
from seed import seed_legal_priors

# ---------------------------------------------------------------------------
# Topic definitions — each entry drives one LLM call
# ---------------------------------------------------------------------------

TOPICS: Dict[str, Dict[str, Any]] = {

    # ── Residential Tenancy (SA) ──────────────────────────────────────────
    "sa_repairs": {
        "label": "SA Residential — Repairs & Maintenance",
        "jurisdiction": "SA",
        "statute": "Residential Tenancies Act 1995 (SA) s68-s70",
        "prompt": (
            "Generate causal legal edges for a landlord's failure to repair rental property in South Australia.\n"
            "Cover: urgent vs non-urgent repairs, reasonable time to repair, tenant's right to arrange repairs,\n"
            "compensation claims, rent reduction entitlement, SACAT applications."
        ),
    },
    "sa_bond": {
        "label": "SA Residential — Bond Disputes",
        "jurisdiction": "SA",
        "statute": "Residential Tenancies Act 1995 (SA) s59-s67",
        "prompt": (
            "Generate causal legal edges for rental bond disputes in South Australia.\n"
            "Cover: lodging bond with CBS, claim on bond for damage vs fair wear and tear,\n"
            "bond refund timelines, disputed deductions, SACAT bond hearing."
        ),
    },
    "sa_eviction": {
        "label": "SA Residential — Eviction & Termination",
        "jurisdiction": "SA",
        "statute": "Residential Tenancies Act 1995 (SA) s79-s100",
        "prompt": (
            "Generate causal legal edges for tenancy termination and eviction in South Australia.\n"
            "Cover: no-fault eviction notice periods (fixed term vs periodic), breach notices,\n"
            "non-payment of rent, retaliatory eviction, SACAT challenge to eviction."
        ),
    },
    "sa_rent_increase": {
        "label": "SA Residential — Rent Increases",
        "jurisdiction": "SA",
        "statute": "Residential Tenancies Act 1995 (SA) s55-s58",
        "prompt": (
            "Generate causal legal edges for rent increases in South Australian residential tenancy.\n"
            "Cover: minimum notice period, frequency limits, excessive rent increase, SACAT review."
        ),
    },
    "sa_entry": {
        "label": "SA Residential — Landlord Entry Rights",
        "jurisdiction": "SA",
        "statute": "Residential Tenancies Act 1995 (SA) s71-s74",
        "prompt": (
            "Generate causal legal edges for landlord entry to rental premises in South Australia.\n"
            "Cover: required notice periods (24h, 7 days), permitted purposes, inspection frequency limits,\n"
            "breach of quiet enjoyment, tenant remedies."
        ),
    },
    "sa_rooming": {
        "label": "SA Rooming Houses",
        "jurisdiction": "SA",
        "statute": "Residential Tenancies Act 1995 (SA) Part 4",
        "prompt": (
            "Generate causal legal edges for rooming house (boarding house) residents in South Australia.\n"
            "Cover: written agreement, notice to leave, room entry, shared facilities, bond."
        ),
    },

    # ── Family Violence & IVO (SA) ────────────────────────────────────────
    "sa_ivo_application": {
        "label": "SA — Intervention Order Application",
        "jurisdiction": "SA",
        "statute": "Intervention Orders (Prevention of Abuse) Act 2009 (SA)",
        "prompt": (
            "Generate causal legal edges for applying for an intervention order in South Australia.\n"
            "Cover: police IVO vs private application, interim order, consent order, contested hearing,\n"
            "grounds for making an order, naming children, mutual orders."
        ),
    },
    "sa_ivo_breach": {
        "label": "SA — IVO Breach & Enforcement",
        "jurisdiction": "SA",
        "statute": "Intervention Orders (Prevention of Abuse) Act 2009 (SA) s31",
        "prompt": (
            "Generate causal legal edges for breaching an intervention order in South Australia.\n"
            "Cover: criminal offence for breach, arrest powers, aggravated breach, mandatory reporting,\n"
            "victim safety planning, protection order variation."
        ),
    },
    "sa_family_violence_tenancy": {
        "label": "SA — Family Violence & Tenancy",
        "jurisdiction": "SA",
        "statute": "Residential Tenancies Act 1995 (SA) s80A",
        "prompt": (
            "Generate causal legal edges for victims of family violence in South Australian tenancy law.\n"
            "Cover: right to terminate fixed-term tenancy early, changing locks, removing perpetrator from lease,\n"
            "protection of bond, SACAT emergency hearings."
        ),
    },

    # ── Wills & Estates (SA) ─────────────────────────────────────────────
    "sa_intestacy": {
        "label": "SA — Intestacy (Dying Without a Will)",
        "jurisdiction": "SA",
        "statute": "Administration and Probate Act 1919 (SA) Part 3A",
        "prompt": (
            "Generate causal legal edges for intestacy (dying without a will) in South Australia.\n"
            "Cover: distribution to spouse, children, parents, siblings in priority order,\n"
            "de facto partner rights, dependent children's entitlements, letters of administration."
        ),
    },
    "sa_will_validity": {
        "label": "SA — Will Validity",
        "jurisdiction": "SA",
        "statute": "Wills Act 1936 (SA)",
        "prompt": (
            "Generate causal legal edges for will validity in South Australia.\n"
            "Cover: formal requirements (writing, signature, witnesses), testamentary capacity,\n"
            "undue influence, fraud, revival of revoked wills, informal wills."
        ),
    },
    "sa_family_provision": {
        "label": "SA — Family Provision Claims",
        "jurisdiction": "SA",
        "statute": "Inheritance (Family Provision) Act 1972 (SA)",
        "prompt": (
            "Generate causal legal edges for family provision (contesting a will) in South Australia.\n"
            "Cover: eligible applicants (spouse, child, de facto), time limits, factors the court considers,\n"
            "adequate provision test, estate assets available, impact on other beneficiaries."
        ),
    },

    # ── Workers Compensation (SA) ─────────────────────────────────────────
    "sa_workers_comp_claim": {
        "label": "SA — Workers Compensation Claim",
        "jurisdiction": "SA",
        "statute": "Return to Work Act 2014 (SA)",
        "prompt": (
            "Generate causal legal edges for workers compensation claims in South Australia.\n"
            "Cover: reportable injury, claim lodgement, employer obligations, insurer acceptance/rejection,\n"
            "medical expenses, income replacement, dispute with insurer."
        ),
    },
    "sa_workers_comp_return": {
        "label": "SA — Return to Work & Permanent Impairment",
        "jurisdiction": "SA",
        "statute": "Return to Work Act 2014 (SA) Part 4-5",
        "prompt": (
            "Generate causal legal edges for return to work and permanent impairment in South Australian workers comp.\n"
            "Cover: suitable employment obligations, medical assessment, whole person impairment rating,\n"
            "lump sum entitlement, common law damages, RTWSA review."
        ),
    },

    # ── Equal Opportunity (SA) ────────────────────────────────────────────
    "sa_discrimination_employment": {
        "label": "SA — Workplace Discrimination",
        "jurisdiction": "SA",
        "statute": "Equal Opportunity Act 1984 (SA)",
        "prompt": (
            "Generate causal legal edges for workplace discrimination in South Australia.\n"
            "Cover: protected attributes (race, sex, disability, age, pregnancy, sexual orientation),\n"
            "direct vs indirect discrimination, harassment, victimisation, complaint to EOC."
        ),
    },
    "sa_discrimination_services": {
        "label": "SA — Discrimination in Goods & Services",
        "jurisdiction": "SA",
        "statute": "Equal Opportunity Act 1984 (SA) Part 4",
        "prompt": (
            "Generate causal legal edges for discrimination in goods, services and accommodation in South Australia.\n"
            "Cover: refusal of service, different terms, disability access, reasonable adjustments,\n"
            "complaint process and remedies."
        ),
    },

    # ── Criminal Law (SA) ─────────────────────────────────────────────────
    "sa_bail": {
        "label": "SA — Bail Applications",
        "jurisdiction": "SA",
        "statute": "Bail Act 1985 (SA)",
        "prompt": (
            "Generate causal legal edges for bail in South Australia.\n"
            "Cover: right to bail vs presumption against bail, serious offences, bail conditions,\n"
            "breach of bail, surety, show cause requirement, police bail vs court bail."
        ),
    },
    "sa_criminal_assault": {
        "label": "SA — Criminal Assault",
        "jurisdiction": "SA",
        "statute": "Criminal Law Consolidation Act 1935 (SA) s20-s23",
        "prompt": (
            "Generate causal legal edges for assault charges in South Australia.\n"
            "Cover: common assault, aggravated assault, assault causing harm, defences (consent, self-defence),\n"
            "sentencing factors, victim compensation, Magistrates Court vs District Court."
        ),
    },
    "sa_criminal_theft": {
        "label": "SA — Theft & Property Offences",
        "jurisdiction": "SA",
        "statute": "Criminal Law Consolidation Act 1935 (SA) s134-s138",
        "prompt": (
            "Generate causal legal edges for theft and property offences in South Australia.\n"
            "Cover: elements of theft, receiving stolen property, shoplifting, trespass, robbery,\n"
            "value thresholds, sentencing, first offender considerations."
        ),
    },
    "sa_criminal_drug": {
        "label": "SA — Drug Offences",
        "jurisdiction": "SA",
        "statute": "Controlled Substances Act 1984 (SA)",
        "prompt": (
            "Generate causal legal edges for drug offences in South Australia.\n"
            "Cover: possession vs trafficking, personal use quantities, cannabis expiation,\n"
            "prescribed equipment, diversion programme eligibility, court sentencing."
        ),
    },
    "sa_traffic": {
        "label": "SA — Traffic Offences",
        "jurisdiction": "SA",
        "statute": "Road Traffic Act 1961 (SA) / Motor Vehicles Act 1959 (SA)",
        "prompt": (
            "Generate causal legal edges for traffic offences in South Australia.\n"
            "Cover: drink driving (PCA offences, BAC levels), licence disqualification, demerit points,\n"
            "driving while disqualified, speeding thresholds, expiation notices vs court."
        ),
    },
    "sa_criminal_process": {
        "label": "SA — Criminal Court Process",
        "jurisdiction": "SA",
        "statute": "Summary Procedure Act 1921 (SA) / Criminal Law (Sentencing) Act 1988 (SA)",
        "prompt": (
            "Generate causal legal edges for criminal court procedure in South Australia.\n"
            "Cover: summary vs indictable offences, plea options, Magistrates vs District vs Supreme Court,\n"
            "sentencing options (fine, bond, imprisonment, suspended), spent convictions."
        ),
    },

    # ── Employment (Federal) ──────────────────────────────────────────────
    "fed_unfair_dismissal": {
        "label": "Federal — Unfair Dismissal",
        "jurisdiction": "federal",
        "statute": "Fair Work Act 2009 (Cth) s385-s387",
        "prompt": (
            "Generate causal legal edges for unfair dismissal claims under the Fair Work Act.\n"
            "Cover: eligibility (minimum employment period, earnings threshold), valid reason,\n"
            "procedural fairness, genuine redundancy exclusion, reinstatement vs compensation, 21-day time limit."
        ),
    },
    "fed_general_protections": {
        "label": "Federal — General Protections (Adverse Action)",
        "jurisdiction": "federal",
        "statute": "Fair Work Act 2009 (Cth) Part 3-1",
        "prompt": (
            "Generate causal legal edges for general protections / adverse action under the Fair Work Act.\n"
            "Cover: exercising workplace right, taking industrial action, discrimination attributes,\n"
            "reverse onus of proof, remedies (reinstatement, compensation, penalties), 21-day limit."
        ),
    },
    "fed_workplace_bullying": {
        "label": "Federal — Workplace Bullying",
        "jurisdiction": "federal",
        "statute": "Fair Work Act 2009 (Cth) Part 6-4B",
        "prompt": (
            "Generate causal legal edges for workplace bullying applications under the Fair Work Act.\n"
            "Cover: definition of bullying, reasonable management action exclusion, FWC stop bullying order,\n"
            "individual vs systemic bullying, risk to health and safety."
        ),
    },
    "fed_contractor": {
        "label": "Federal — Employee vs Independent Contractor",
        "jurisdiction": "federal",
        "statute": "Fair Work Act 2009 (Cth) / Fair Work Legislation Amendment (Closing Loopholes) Act 2024",
        "prompt": (
            "Generate causal legal edges for employee vs independent contractor classification under federal law.\n"
            "Cover: multi-factor test (control, integration, equipment, tax), sham contracting,\n"
            "entitlements owed if misclassified, Fair Work Commission application."
        ),
    },
    "fed_parental_leave": {
        "label": "Federal — Parental Leave",
        "jurisdiction": "federal",
        "statute": "Paid Parental Leave Act 2010 (Cth) / Fair Work Act 2009 s67-s85",
        "prompt": (
            "Generate causal legal edges for parental leave entitlements under federal law.\n"
            "Cover: unpaid parental leave eligibility (12 months service), government paid parental leave,\n"
            "return to same role, flexible parental leave, redundancy while on leave."
        ),
    },
    "fed_enterprise_agreements": {
        "label": "Federal — Enterprise Agreements",
        "jurisdiction": "federal",
        "statute": "Fair Work Act 2009 (Cth) Part 2-4",
        "prompt": (
            "Generate causal legal edges for enterprise agreement disputes under the Fair Work Act.\n"
            "Cover: terms of agreement vs modern award, breach of EA, varying an EA,\n"
            "better off overall test (BOOT), individual flexibility arrangements."
        ),
    },
    "fed_wages_entitlements": {
        "label": "Federal — Wages & Entitlement Recovery",
        "jurisdiction": "federal",
        "statute": "Fair Work Act 2009 (Cth) Part 2-1 / s545",
        "prompt": (
            "Generate causal legal edges for wage theft and underpayment claims under federal law.\n"
            "Cover: minimum wage, penalty rates, overtime, annual leave payout, time limits (6 years),\n"
            "Fair Work Ombudsman complaint, small claims court, back-pay."
        ),
    },

    # ── Consumer Law (Federal / ACL) ──────────────────────────────────────
    "fed_consumer_goods": {
        "label": "Federal — Consumer Guarantees (Goods)",
        "jurisdiction": "federal",
        "statute": "Australian Consumer Law (Cth) s54-s64",
        "prompt": (
            "Generate causal legal edges for consumer guarantee claims about goods under the ACL.\n"
            "Cover: acceptable quality, fit for purpose, matching description, major vs minor failure,\n"
            "right to repair/replacement/refund, time limits for claims, trader obligations."
        ),
    },
    "fed_consumer_services": {
        "label": "Federal — Consumer Guarantees (Services)",
        "jurisdiction": "federal",
        "statute": "Australian Consumer Law (Cth) s60-s62",
        "prompt": (
            "Generate causal legal edges for consumer guarantee claims about services under the ACL.\n"
            "Cover: due care and skill, fitness for purpose, reasonable time to complete,\n"
            "tradesperson defective work, remedies, AFCA for financial services."
        ),
    },
    "fed_misleading_conduct": {
        "label": "Federal — Misleading or Deceptive Conduct",
        "jurisdiction": "federal",
        "statute": "Australian Consumer Law (Cth) s18-s30",
        "prompt": (
            "Generate causal legal edges for misleading or deceptive conduct under the ACL.\n"
            "Cover: false advertising, bait advertising, drip pricing, pressure selling,\n"
            "unconscionable conduct, ACCC complaint, civil remedy, small business protections."
        ),
    },
    "fed_consumer_contracts": {
        "label": "Federal — Unfair Contract Terms",
        "jurisdiction": "federal",
        "statute": "Australian Consumer Law (Cth) s23-s28",
        "prompt": (
            "Generate causal legal edges for unfair contract terms in standard form contracts under the ACL.\n"
            "Cover: standard form definition, unfair term criteria, void terms, small business protections,\n"
            "ACCC enforcement."
        ),
    },

    # ── Debt & Hardship (Federal) ─────────────────────────────────────────
    "fed_debt_collection": {
        "label": "Federal — Debt Collection Practices",
        "jurisdiction": "federal",
        "statute": "ASIC Act 2001 (Cth) / Privacy Act 1988 / ACCC guidelines",
        "prompt": (
            "Generate causal legal edges for debt collection disputes under federal law.\n"
            "Cover: prohibited contact methods, frequency of contact, harassment, false representations,\n"
            "statute of limitations (6 years), debt validation, AFCA complaint."
        ),
    },
    "fed_hardship": {
        "label": "Federal — Credit Hardship & Responsible Lending",
        "jurisdiction": "federal",
        "statute": "National Credit Code (Cth) s72-s74",
        "prompt": (
            "Generate causal legal edges for credit contract hardship provisions under federal law.\n"
            "Cover: hardship notice requirements, lender obligation to respond in 21 days,\n"
            "hardship variation (extend term, reduce repayments), court application if refused."
        ),
    },
    "fed_bankruptcy": {
        "label": "Federal — Personal Insolvency & Bankruptcy",
        "jurisdiction": "federal",
        "statute": "Bankruptcy Act 1966 (Cth)",
        "prompt": (
            "Generate causal legal edges for personal insolvency in Australia.\n"
            "Cover: sequestration order, voluntary bankruptcy, debt agreement (Part IX),\n"
            "personal insolvency agreement (Part X), consequences (assets vest, travel restrictions),\n"
            "protected assets, discharge after 3 years."
        ),
    },

    # ── Social Security / Centrelink ──────────────────────────────────────
    "fed_centrelink_payment": {
        "label": "Federal — Centrelink Payments & Eligibility",
        "jurisdiction": "federal",
        "statute": "Social Security Act 1991 (Cth)",
        "prompt": (
            "Generate causal legal edges for Centrelink payment eligibility and disputes.\n"
            "Cover: JobSeeker, disability support pension, carer payment, family tax benefit,\n"
            "income and asset test, mutual obligation, payment suspension, review rights."
        ),
    },
    "fed_centrelink_debt": {
        "label": "Federal — Centrelink Debt & Recovery",
        "jurisdiction": "federal",
        "statute": "Social Security (Administration) Act 1999 (Cth) Part 5",
        "prompt": (
            "Generate causal legal edges for Centrelink overpayment debt recovery.\n"
            "Cover: overpayment notice, review and appeal rights (AAT), payment arrangement,\n"
            "waiver of debt on grounds of hardship, limitation on recovery period."
        ),
    },

    # ── Privacy (Federal) ────────────────────────────────────────────────
    "fed_privacy": {
        "label": "Federal — Privacy & Data Rights",
        "jurisdiction": "federal",
        "statute": "Privacy Act 1988 (Cth) / Australian Privacy Principles",
        "prompt": (
            "Generate causal legal edges for privacy rights under the Australian Privacy Principles.\n"
            "Cover: collection and use of personal information, right of access, correction,\n"
            "data breach notification, OAIC complaint, organisations covered vs exempt."
        ),
    },

    # ── Family Law (Federal) ──────────────────────────────────────────────
    "fed_parenting_orders": {
        "label": "Federal — Parenting Orders",
        "jurisdiction": "federal",
        "statute": "Family Law Act 1975 (Cth) Part VII",
        "prompt": (
            "Generate causal legal edges for parenting order disputes under the Family Law Act.\n"
            "Cover: best interests of the child, equal shared parental responsibility,\n"
            "live with vs spend time with orders, parenting plan vs court order, recovery orders,\n"
            "family violence consideration."
        ),
    },
    "fed_property_settlement": {
        "label": "Federal — Property Settlement",
        "jurisdiction": "federal",
        "statute": "Family Law Act 1975 (Cth) Part VIII",
        "prompt": (
            "Generate causal legal edges for property settlement after separation under the Family Law Act.\n"
            "Cover: de facto vs married, 12-month time limit (de facto), 12-month limit (divorce),\n"
            "asset pool identification, contributions assessment, future needs, superannuation splitting."
        ),
    },
    "fed_child_support": {
        "label": "Federal — Child Support",
        "jurisdiction": "federal",
        "statute": "Child Support (Assessment) Act 1989 (Cth)",
        "prompt": (
            "Generate causal legal edges for child support assessments and disputes.\n"
            "Cover: Services Australia assessment formula, change of assessment application,\n"
            "non-payment enforcement, private agreement registration, overseas income."
        ),
    },

    # ── Commercial / Small Business (SA) ─────────────────────────────────
    "sa_commercial_lease": {
        "label": "SA — Commercial Lease Disputes",
        "jurisdiction": "SA",
        "statute": "Retail and Commercial Leases Act 1995 (SA)",
        "prompt": (
            "Generate causal legal edges for commercial and retail lease disputes in South Australia.\n"
            "Cover: disclosure obligations, key money prohibition, rent review mechanisms,\n"
            "assignment and subletting, landlord's consent, lease termination for breach."
        ),
    },
    "sa_neighbourhood": {
        "label": "SA — Neighbourhood Disputes",
        "jurisdiction": "SA",
        "statute": "Fences Act 1975 (SA) / Nuisance common law",
        "prompt": (
            "Generate causal legal edges for neighbourhood disputes in South Australia.\n"
            "Cover: dividing fence cost sharing, tree overhanging or root damage, noise nuisance,\n"
            "encroachment, trespass, local council complaints, Magistrates Court minor civil action."
        ),
    },
    "sa_small_claims": {
        "label": "SA — Small Claims & SACAT",
        "jurisdiction": "SA",
        "statute": "Magistrates Court Act 1991 (SA) / SACAT Act 2013 (SA)",
        "prompt": (
            "Generate causal legal edges for small claims and SACAT applications in South Australia.\n"
            "Cover: jurisdictional limits (Magistrates minor civil $25k, SACAT tenancy),\n"
            "self-representation, filing procedure, hearing process, enforcement of orders."
        ),
    },

    # ── Mental Health (SA) ────────────────────────────────────────────────
    "sa_mental_health": {
        "label": "SA — Mental Health & Involuntary Treatment",
        "jurisdiction": "SA",
        "statute": "Mental Health Act 2009 (SA)",
        "prompt": (
            "Generate causal legal edges for mental health law in South Australia.\n"
            "Cover: involuntary admission criteria, community treatment order,\n"
            "patient rights (advocate, tribunal review), authorised mental health practitioner powers,\n"
            "SACAT Mental Health Review Tribunal."
        ),
    },

    # ── Guardianship & Powers of Attorney (SA) ────────────────────────────
    "sa_guardianship": {
        "label": "SA — Guardianship & Decision-Making",
        "jurisdiction": "SA",
        "statute": "Guardianship and Administration Act 1993 (SA) / Powers of Attorney and Agency Act 1984 (SA)",
        "prompt": (
            "Generate causal legal edges for guardianship and financial administration in South Australia.\n"
            "Cover: losing capacity, SACAT guardianship order, limited vs plenary guardianship,\n"
            "enduring power of attorney vs general, Public Advocate, Public Trustee."
        ),
    },
}

# ---------------------------------------------------------------------------
# LLM call — mirrors pattern in query.py
# ---------------------------------------------------------------------------

EDGE_GENERATION_PROMPT = """You are an expert in South Australian and Australian federal law.

Generate a comprehensive list of causal legal relationships for the following legal topic:

TOPIC: {label}
JURISDICTION: {jurisdiction}
STATUTE: {statute}
FOCUS: {prompt}

IMPORTANT RULES:
1. Every "cause" and "effect" must be a snake_case string (e.g. "landlord_fails_urgent_repair")
2. Cause strings represent facts, conditions, or intermediate states
3. Effect strings represent outcomes or downstream conditions
4. confidence is a float 0.0-1.0 representing how reliably this cause leads to this effect under the given statute
5. condition is a string (or null) for an additional gate condition that must also be true
6. statute is the specific act and section

Return ONLY a JSON array. No explanation, no markdown fences. Example format:
[
  {{"cause": "landlord_fails_urgent_repair", "effect": "tenant_may_arrange_repair", "confidence": 0.9, "condition": null, "statute": "Residential Tenancies Act 1995 (SA) s68"}},
  {{"cause": "tenant_may_arrange_repair", "effect": "tenant_entitled_to_cost_reimbursement", "confidence": 0.85, "condition": null, "statute": "Residential Tenancies Act 1995 (SA) s68(3)"}}
]

Generate at least 25 edges covering the full range of scenarios a community legal centre would see.
Cover both directions: what happens when things go wrong AND what happens when they go right.
Include outcome nodes that end in: _eligible, _valid, _invalid, _breach, _ordered, _dismissed, _liable, _exempt."""


def _call_llm(prompt: str) -> Optional[str]:
    """Call Claude Haiku (preferred) or Ollama."""
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if api_key:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=api_key)
            msg = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=8000,
                messages=[{"role": "user", "content": prompt}],
            )
            return msg.content[0].text
        except Exception as e:
            print(f"  [Anthropic error] {e}", file=sys.stderr)

    # Fallback: Ollama
    try:
        import requests as _req
        resp = _req.post(
            "http://localhost:11434/api/generate",
            json={
                "model": os.environ.get("LLM_MODEL", "qwen2.5-coder:7b"),
                "prompt": prompt,
                "stream": False,
                "options": {"num_ctx": 8192},
            },
            timeout=120,
        )
        return resp.json().get("response", "")
    except Exception as e:
        print(f"  [Ollama error] {e}", file=sys.stderr)
        return None


def _extract_json(text: str) -> Optional[List[Dict[str, Any]]]:
    """Extract JSON array from LLM response, handling markdown fences."""
    text = text.strip()
    # Strip markdown fences
    for fence in ("```json", "```"):
        if text.startswith(fence):
            text = text[len(fence):]
            if text.endswith("```"):
                text = text[:-3]
            break
    # Find the JSON array
    start = text.find("[")
    end   = text.rfind("]")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def _validate_edge(edge: Any) -> Optional[Dict[str, Any]]:
    """Return a clean edge dict or None if invalid."""
    if not isinstance(edge, dict):
        return None
    cause  = edge.get("cause", "")
    effect = edge.get("effect", "")
    if not cause or not effect:
        return None
    # Sanitise to snake_case
    cause  = cause.lower().replace(" ", "_").replace("-", "_")
    effect = effect.lower().replace(" ", "_").replace("-", "_")
    return {
        "cause":      cause,
        "effect":     effect,
        "condition":  edge.get("condition") or None,
        "confidence": float(edge.get("confidence", 0.7)),
        "statute":    str(edge.get("statute", "")),
    }


# ---------------------------------------------------------------------------
# Expand a single topic
# ---------------------------------------------------------------------------

def expand_topic(
    topic_key: str,
    topic: Dict[str, Any],
    cg: LegalCausalGraph,
    dry_run: bool = False,
) -> Tuple[int, int]:
    """Expand one topic. Returns (edges_added, edges_skipped)."""
    prompt = EDGE_GENERATION_PROMPT.format(
        label=topic["label"],
        jurisdiction=topic["jurisdiction"],
        statute=topic["statute"],
        prompt=topic["prompt"],
    )

    print(f"\n[{topic_key}] {topic['label']}")
    print(f"  Calling LLM...", end="", flush=True)
    t0   = time.time()
    text = _call_llm(prompt)
    elapsed = time.time() - t0
    print(f" {elapsed:.1f}s")

    if not text:
        print("  ERROR: No response from LLM")
        return 0, 0

    edges_raw = _extract_json(text)
    if not edges_raw:
        print(f"  ERROR: Could not parse JSON from response")
        print(f"  Raw (first 300 chars): {text[:300]}")
        return 0, 0

    valid_edges = [_validate_edge(e) for e in edges_raw]
    valid_edges = [e for e in valid_edges if e is not None]

    added   = 0
    skipped = 0
    new_edges = []

    for e in valid_edges:
        key = e["condition"] or "none"
        if cg.graph.has_edge(e["cause"], e["effect"], key=key):
            skipped += 1
            continue
        if dry_run:
            print(f"  [DRY] {e['cause']} → {e['effect']} ({e['confidence']:.0%}) [{e['statute'][:50]}]")
            added += 1
        else:
            new_edges.append({
                "cause":       e["cause"],
                "effect":      e["effect"],
                "condition":   e["condition"],
                "confidence":  e["confidence"],
                "provenance":  "llm_expansion",
                "jurisdiction": topic["jurisdiction"],
                "source":      e["statute"],
            })
            added += 1

    if not dry_run and new_edges:
        cg.seed(new_edges)

    print(f"  Added {added} edges, skipped {skipped} existing")
    return added, skipped


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Expand CGLA-Legal causal graph using LLM")
    parser.add_argument("--topic",   help="Expand one or more topics by key", nargs="+")
    parser.add_argument("--list",    action="store_true", help="List available topic keys")
    parser.add_argument("--dry-run", action="store_true", help="Print edges without saving")
    parser.add_argument("--stats",   action="store_true", help="Print graph stats and exit")
    args = parser.parse_args()

    if args.list:
        for key, t in TOPICS.items():
            print(f"  {key:<35} {t['label']}")
        return

    db_path = os.path.join(os.path.dirname(__file__), "legal_graph.db")
    cg = LegalCausalGraph(db_path=db_path)
    cg.seed(seed_legal_priors())

    if args.stats:
        print(f"Graph: {cg.node_count} nodes, {cg.edge_count} edges")
        return

    print(f"Graph before: {cg.node_count} nodes, {cg.edge_count} edges")

    topics_to_run = {}
    if args.topic:
        for t in args.topic:
            if t not in TOPICS:
                print(f"Unknown topic '{t}'. Run --list to see options.")
                sys.exit(1)
            topics_to_run[t] = TOPICS[t]
    else:
        topics_to_run = TOPICS

    total_added   = 0
    total_skipped = 0
    for key, topic in topics_to_run.items():
        added, skipped = expand_topic(key, topic, cg, dry_run=args.dry_run)
        total_added   += added
        total_skipped += skipped

    print(f"\n{'─'*50}")
    print(f"Done. Added {total_added} edges, skipped {total_skipped} existing.")
    if not args.dry_run:
        print(f"Graph after: {cg.node_count} nodes, {cg.edge_count} edges")


if __name__ == "__main__":
    main()
