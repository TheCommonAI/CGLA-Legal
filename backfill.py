"""AustLII citation backfill — promotes unverified graph edges to statute-verified.

For each unverified edge, the LLM proposes a statute section. We verify it
exists on AustLII. If confirmed, the edge is promoted to verified with the
citation attached. Edges that can't be confirmed are flagged for manual review.

Usage:
  python3 backfill.py                    # process all unverified edges
  python3 backfill.py --domain tenancy   # process one domain only
  python3 backfill.py --dry-run          # show what would happen, no changes
  python3 backfill.py --stats            # show current verification stats
  python3 backfill.py --migrate          # just run the migration, no backfill
"""

import argparse
import json
import os
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import requests

from causal_graph import LegalCausalGraph
from seed import seed_legal_priors

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
OLLAMA_URL = "http://localhost:11434/api/generate"

# ── Domain detection ──────────────────────────────────────────────────────────

DOMAIN_PATTERNS = {
    "tenancy": ["landlord", "tenant", "rent", "bond", "notice", "lease", "evict",
                "periodic", "sacat", "entry_without", "inspection", "rooming"],
    "employment": ["employer", "employee", "dismissal", "unfair", "redundan",
                   "workplace", "wage", "overtime", "award", "enterprise_agreement",
                   "bullying", "general_protection", "parental_leave", "contractor"],
    "consumer": ["goods", "consumer", "trader", "purchase", "product", "warranty",
                 "acl", "refund", "repair_remedy", "misleading", "acceptable_quality"],
    "family_violence": ["intervention_order", "ivo", "family_violence", "respondent_breach",
                        "victim_applies", "interim_order"],
    "wills": ["testator", "will_", "intestacy", "estate", "probate", "beneficiary",
              "family_provision", "executor"],
    "workers_comp": ["work_injury", "worker_", "insurer", "return_to_work",
                     "impairment", "weekly_payment", "employer_fails_to_notify"],
    "criminal": ["assault", "theft", "bail", "accused", "offence", "sentence",
                 "drug", "controlled_substance", "traffic", "breath"],
    "discrimination": ["discrimination", "protected_attribute", "harassment",
                       "equal_opportunity", "reasonable_adjustment"],
    "debt": ["debt", "borrower", "lender", "bankruptcy", "hardship", "credit",
             "statute_barred", "collector"],
    "centrelink": ["centrelink", "jobseeker", "activity_test", "overpayment",
                   "social_security", "age_pension", "carer_payment"],
    "family_law": ["parenting", "custody", "child_support", "property_settlement",
                   "family_court", "paying_parent"],
    "privacy": ["privacy", "data_breach", "organisation_fails", "oaic"],
    "commercial": ["commercial_lease", "retail_lease", "outgoing", "key_money"],
}

DOMAIN_STATUTES = {
    "tenancy":         "Residential Tenancies Act 1995 (SA)",
    "employment":      "Fair Work Act 2009 (Cth)",
    "consumer":        "Australian Consumer Law (Competition and Consumer Act 2010 Sch 2) (Cth)",
    "family_violence": "Intervention Orders (Prevention of Abuse) Act 2009 (SA)",
    "wills":           "Wills Act 1936 (SA) / Administration and Probate Act 1919 (SA)",
    "workers_comp":    "Return to Work Act 2014 (SA)",
    "criminal":        "Criminal Law Consolidation Act 1935 (SA) / Bail Act 1985 (SA)",
    "discrimination":  "Equal Opportunity Act 1984 (SA)",
    "debt":            "National Credit Code / Bankruptcy Act 1966 (Cth)",
    "centrelink":      "Social Security Act 1991 (Cth)",
    "family_law":      "Family Law Act 1975 (Cth) / Child Support (Assessment) Act 1989 (Cth)",
    "privacy":         "Privacy Act 1988 (Cth)",
    "commercial":      "Retail and Commercial Leases Act 1995 (SA)",
    "other":           "general Australian law",
}

AUSTLII_BASE = "https://www.austlii.edu.au"


def detect_domain(cause: str, effect: str) -> str:
    combined = f"{cause} {effect}".lower()
    for domain, patterns in DOMAIN_PATTERNS.items():
        if any(p in combined for p in patterns):
            return domain
    return "other"


# ── LLM citation proposal ─────────────────────────────────────────────────────

CITATION_PROMPT = """You are a South Australian and Australian federal law expert.

For each edge below, identify the specific statute section that makes this a legal rule.
Respond with ONLY a JSON array — one object per edge — in the same order.

Each object must have:
- "idx": the index number provided
- "statute": exact act name and section (e.g. "Residential Tenancies Act 1995 (SA) s.72")
  OR "none" if no specific section directly supports this edge
- "confidence": "high" (directly stated in act), "medium" (strongly implied), or "low" (inferred)

The relevant act for these edges is: {statute_name}

Edges:
{edges_json}

JSON array:"""


def _call_llm(prompt: str) -> Optional[str]:
    if ANTHROPIC_API_KEY:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
            msg = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=4096,
                temperature=0.1,
                messages=[{"role": "user", "content": prompt}],
            )
            return msg.content[0].text
        except Exception as e:
            print(f"  [llm] Anthropic error: {e}")
    try:
        resp = requests.post(OLLAMA_URL, json={
            "model": "qwen2.5:1.5b",
            "prompt": prompt,
            "stream": False,
            "options": {"num_ctx": 4096, "temperature": 0.1},
        }, timeout=120)
        resp.raise_for_status()
        return resp.json().get("response", "")
    except Exception as e:
        print(f"  [llm] Ollama error: {e}")
    return None


def propose_citations(edges: List[Dict], statute_name: str) -> List[Dict]:
    """Ask LLM to propose statute citations for a batch of edges."""
    edges_input = [
        {"idx": i, "cause": e["cause"].replace("_", " "),
         "effect": e["effect"].replace("_", " ")}
        for i, e in enumerate(edges)
    ]
    prompt = CITATION_PROMPT.format(
        statute_name=statute_name,
        edges_json=json.dumps(edges_input, indent=2),
    )
    raw = _call_llm(prompt)
    if not raw:
        return []
    try:
        start = raw.find("[")
        end   = raw.rfind("]") + 1
        if start < 0 or end <= start:
            return []
        return json.loads(raw[start:end])
    except Exception:
        return []


# ── AustLII verification ──────────────────────────────────────────────────────

def verify_austlii(citation: str) -> Tuple[bool, str]:
    """Search AustLII for a citation. Returns (found, url_or_reason)."""
    if not citation or citation.lower() == "none":
        return False, "no citation"

    query = citation.replace(" ", "+").replace("(", "").replace(")", "")
    search_url = f"{AUSTLII_BASE}/cgi-bin/sinosrch.cgi?query={query}&method=auto&results=5"

    try:
        headers = {"User-Agent": "CGLA-Legal/1.0 (legal research; contact hedrick.miles@gmail.com)"}
        resp = requests.get(search_url, timeout=15, headers=headers)
        if resp.status_code != 200:
            return False, f"HTTP {resp.status_code}"

        text = resp.text.lower()
        act_words = [w for w in citation.lower().split() if len(w) > 3
                     and w not in ("act", "the", "and", "for", "with")]
        matches = sum(1 for w in act_words if w in text)
        if matches >= 2:
            return True, search_url
        return False, "citation not found in AustLII results"

    except Exception as e:
        return False, f"fetch error: {e}"


# ── Main backfill ─────────────────────────────────────────────────────────────

BATCH_SIZE = 20


def get_unverified_edges(cg: LegalCausalGraph) -> List[Dict]:
    edges = []
    for u, v, key, data in cg.graph.edges(keys=True, data=True):
        if not data.get("verified", False):
            edges.append({
                "cause": u, "effect": v, "key": key,
                "provenance": data.get("provenance", "unknown"),
                "current_statute": data.get("statute"),
            })
    return edges


def backfill_domain(
    cg: LegalCausalGraph,
    domain: str,
    edges: List[Dict],
    dry_run: bool = False,
) -> Dict[str, int]:
    statute_name = DOMAIN_STATUTES.get(domain, "general Australian law")
    print(f"\n[{domain}] {len(edges)} unverified edges · statute: {statute_name}")

    promoted = 0
    flagged  = 0

    for batch_start in range(0, len(edges), BATCH_SIZE):
        batch = edges[batch_start:batch_start + BATCH_SIZE]
        print(f"  Batch {batch_start//BATCH_SIZE + 1}: {len(batch)} edges → LLM...")

        proposals = propose_citations(batch, statute_name)
        time.sleep(0.5)

        for proposal in proposals:
            idx = proposal.get("idx")
            if idx is None or idx >= len(batch):
                continue

            edge     = batch[idx]
            citation = proposal.get("statute", "none")
            conf     = proposal.get("confidence", "low")

            if citation == "none" or conf == "low":
                flagged += 1
                continue

            found, url = verify_austlii(citation)

            if found:
                print(f"  ✓ {edge['cause']} → {edge['effect']}")
                print(f"    {citation}")
                if not dry_run:
                    cg.mark_verified(edge["cause"], edge["effect"], edge["key"], citation)
                promoted += 1
            else:
                flagged += 1

    return {"promoted": promoted, "flagged": flagged}


def print_stats(cg: LegalCausalGraph) -> None:
    from collections import Counter
    verified     = sum(1 for u,v,k,d in cg.graph.edges(keys=True, data=True) if d.get("verified"))
    unverified   = cg.edge_count - verified
    with_statute = sum(1 for u,v,k,d in cg.graph.edges(keys=True, data=True) if d.get("statute"))

    print(f"\nGraph: {cg.node_count} nodes, {cg.edge_count} edges")
    print(f"  Verified:      {verified:,} ({verified/max(cg.edge_count,1):.0%})")
    print(f"  Unverified:    {unverified:,} ({unverified/max(cg.edge_count,1):.0%})")
    print(f"  With statute:  {with_statute:,} ({with_statute/max(cg.edge_count,1):.0%})")

    prov = Counter(d.get("provenance","?") for u,v,k,d in cg.graph.edges(keys=True, data=True))
    print("\nBy provenance:")
    for p, n in sorted(prov.items(), key=lambda x: -x[1]):
        v = sum(1 for u2,v2,k2,d2 in cg.graph.edges(keys=True, data=True)
                if d2.get("provenance") == p and d2.get("verified"))
        print(f"  {p:<25} {n:>5} edges  ({v} verified)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain",  help="Process only this domain")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stats",   action="store_true")
    parser.add_argument("--migrate", action="store_true", help="Run migration only")
    parser.add_argument("--limit",   type=int, default=0, help="Max edges to process (0=all)")
    args = parser.parse_args()

    db_path = os.path.join(os.path.dirname(__file__), "legal_graph.db")
    cg = LegalCausalGraph(db_path=db_path)
    cg.seed(seed_legal_priors())

    n = cg.migrate_verified_field()
    print(f"Migration: set verified field on {n} edges")

    if args.stats or args.migrate:
        print_stats(cg)
        return

    print_stats(cg)

    unverified = get_unverified_edges(cg)
    if args.domain:
        unverified = [e for e in unverified if detect_domain(e["cause"], e["effect"]) == args.domain]
    if args.limit:
        unverified = unverified[:args.limit]

    print(f"\nProcessing {len(unverified)} unverified edges...")

    by_domain: Dict[str, List] = defaultdict(list)
    for e in unverified:
        by_domain[detect_domain(e["cause"], e["effect"])].append(e)

    total_promoted = 0
    total_flagged  = 0

    for domain, edges in sorted(by_domain.items(), key=lambda x: -len(x[1])):
        r = backfill_domain(cg, domain, edges, dry_run=args.dry_run)
        total_promoted += r["promoted"]
        total_flagged  += r["flagged"]

    print(f"\n{'DRY RUN — ' if args.dry_run else ''}Done.")
    print(f"  Promoted to verified: {total_promoted}")
    print(f"  Flagged for review:   {total_flagged}")

    if not args.dry_run:
        print_stats(cg)


if __name__ == "__main__":
    main()
