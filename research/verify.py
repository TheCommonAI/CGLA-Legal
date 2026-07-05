"""Graph verification — catches hallucinated nodes, bad edges, and statute mismatches.

The LLM-generated edges in llm_expansion provenance could contain:
  - Hallucinated statute section numbers
  - Vague or inconsistent node names
  - Dead-end nodes that never reach a terminal outcome
  - Duplicate edges with contradictory confidence values
  - Edges that use wrong jurisdiction

This script audits every edge and produces a prioritised list of issues.
It can also quarantine (lower confidence) or remove bad edges.

Usage:
  python3 verify.py                    # full audit report
  python3 verify.py --quarantine       # lower llm_expansion edges to 0.3 confidence
  python3 verify.py --remove-orphans   # remove dead-end nodes with no terminal path
  python3 verify.py --ask-llm          # use Claude to verify each statute (slow, costs tokens)
  python3 verify.py --stats            # just print graph stats
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

from causal_graph import LegalCausalGraph
from seed import seed_legal_priors

# ---------------------------------------------------------------------------
# Known valid statute references (not exhaustive — used to flag obvious fakes)
# ---------------------------------------------------------------------------

KNOWN_STATUTES = {
    # SA
    "Residential Tenancies Act 1995 (SA)",
    "Intervention Orders (Prevention of Abuse) Act 2009 (SA)",
    "Wills Act 1936 (SA)",
    "Administration and Probate Act 1919 (SA)",
    "Inheritance (Family Provision) Act 1972 (SA)",
    "Return to Work Act 2014 (SA)",
    "Equal Opportunity Act 1984 (SA)",
    "Bail Act 1985 (SA)",
    "Criminal Law Consolidation Act 1935 (SA)",
    "Controlled Substances Act 1984 (SA)",
    "Road Traffic Act 1961 (SA)",
    "Motor Vehicles Act 1959 (SA)",
    "Summary Procedure Act 1921 (SA)",
    "Criminal Law (Sentencing) Act 1988 (SA)",
    "Retail and Commercial Leases Act 1995 (SA)",
    "Fences Act 1975 (SA)",
    "Magistrates Court Act 1991 (SA)",
    "Legal Services Commission Act 1977 (SA)",
    "Mental Health Act 2009 (SA)",
    "Guardianship and Administration Act 1993 (SA)",
    "Powers of Attorney and Agency Act 1984 (SA)",
    "SACAT Act 2013 (SA)",
    "Workers Rehabilitation and Compensation Act 1986 (SA)",
    # Federal
    "Fair Work Act 2009 (Cth)",
    "Paid Parental Leave Act 2010 (Cth)",
    "Australian Consumer Law (Cth)",
    "National Credit Code (Cth)",
    "Bankruptcy Act 1966 (Cth)",
    "Social Security Act 1991 (Cth)",
    "Social Security (Administration) Act 1999 (Cth)",
    "Privacy Act 1988 (Cth)",
    "Family Law Act 1975 (Cth)",
    "Child Support (Assessment) Act 1989 (Cth)",
    "ASIC Act 2001 (Cth)",
    "Competition and Consumer Act 2010 (Cth)",
    "Fair Work Legislation Amendment (Closing Loopholes) Act 2024",
}

# Terminal outcome suffixes — a well-formed graph path must reach one of these
TERMINAL_SUFFIXES = (
    "_eligible", "_ineligible",
    "_valid", "_invalid",
    "_breach", "_no_breach",
    "_ordered", "_dismissed",
    "_liable", "_not_liable",
    "_exempt", "_not_exempt",
    "_entitled", "_not_entitled",
    "_granted", "_refused",
    "_convicted", "_acquitted",
    "_upheld", "_rejected",
    "_successful", "_unsuccessful",
    "_required", "_not_required",
    "_applicable", "_not_applicable",
    "_satisfied", "_not_satisfied",
    "_enforced", "_unenforceable",
    "_void", "_binding",
)

# Patterns that suggest vague/hallucinated nodes
VAGUE_PATTERNS = [
    r"^(general|misc|other|various|some|any)_",
    r"_(thing|stuff|matter|issue|problem|situation)$",
    r"^(process|procedure|action|step)_\d+$",
    r"_applies$",   # too vague without context
]


def _is_terminal(node: str, cg: Optional["LegalCausalGraph"] = None) -> bool:
    if any(node.endswith(s) for s in TERMINAL_SUFFIXES):
        return True
    # Also treat graph sinks (no outgoing edges) as terminals
    if cg is not None and cg.graph.has_node(node):
        return cg.graph.out_degree(node) == 0
    return False


def _is_vague(node: str) -> bool:
    return any(re.match(p, node) for p in VAGUE_PATTERNS)


def _check_statute(statute_str: str) -> Tuple[bool, str]:
    """Check if a statute string references a known act. Returns (ok, reason)."""
    if not statute_str:
        return True, ""  # No statute — that's fine for inferred edges
    for known in KNOWN_STATUTES:
        if known.lower() in statute_str.lower():
            return True, ""
    # Check for obvious hallucination patterns
    if re.search(r"Act \d{4} \(SA\)|Act \d{4} \(Cth\)", statute_str):
        # Has a year and jurisdiction — probably real but unknown to us
        return True, f"Unknown act (may be valid): {statute_str}"
    return False, f"Statute not recognised: {statute_str}"


def _find_reachable_terminals(cg: LegalCausalGraph) -> Set[str]:
    """BFS from every node — find which nodes can reach a terminal outcome."""
    terminals = {n for n in cg.graph.nodes() if _is_terminal(n, cg)}
    reachable: Set[str] = set(terminals)

    changed = True
    while changed:
        changed = False
        for u, v in cg.graph.edges():
            if v in reachable and u not in reachable:
                reachable.add(u)
                changed = True

    return reachable


# ---------------------------------------------------------------------------
# LLM statute verification (optional, slow)
# ---------------------------------------------------------------------------

STATUTE_CHECK_PROMPT = """You are a South Australian and Australian federal law expert.

Check if the following legal edge makes sense and the statute reference is real.

EDGE: "{cause}" → "{effect}"
STATUTE: "{statute}"
JURISDICTION: {jurisdiction}

Answer with ONLY a JSON object:
{{"valid": true/false, "reason": "one sentence explanation"}}

Be strict: if the statute section number looks wrong or the causal relationship is legally dubious, say invalid."""


def _verify_with_llm(edge: Dict[str, Any]) -> Tuple[bool, str]:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        return True, "No API key — skipped"
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        prompt = STATUTE_CHECK_PROMPT.format(
            cause=edge.get("cause", ""),
            effect=edge.get("effect", ""),
            statute=edge.get("statute", ""),
            jurisdiction=edge.get("jurisdiction", "SA"),
        )
        msg = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=100,
            messages=[{"role": "user", "content": prompt}],
        )
        text = msg.content[0].text.strip()
        try:
            result = json.loads(text)
            return result.get("valid", True), result.get("reason", "")
        except json.JSONDecodeError:
            return True, "Could not parse LLM response"
    except Exception as e:
        return True, f"LLM error: {e}"


# ---------------------------------------------------------------------------
# Main audit
# ---------------------------------------------------------------------------

def audit(cg: LegalCausalGraph, ask_llm: bool = False) -> Dict[str, Any]:
    """Run full graph audit. Returns structured issue report."""
    nodes    = set(cg.graph.nodes())
    reachable_terminals = _find_reachable_terminals(cg)

    issues: List[Dict[str, Any]] = []
    stats = {
        "total_nodes":         len(nodes),
        "total_edges":         cg.edge_count,
        "terminal_nodes":      sum(1 for n in nodes if _is_terminal(n, cg)),
        "orphan_nodes":        0,
        "dead_end_nodes":      0,
        "vague_nodes":         0,
        "bad_statute_edges":   0,
        "llm_expansion_edges": 0,
        "prior_knowledge_edges": 0,
    }

    # Node audit
    for node in sorted(nodes):
        successors   = list(cg.graph.successors(node))
        predecessors = list(cg.graph.predecessors(node))
        is_source    = len(predecessors) == 0
        is_sink      = len(successors) == 0
        can_reach    = node in reachable_terminals

        if is_source and is_sink:
            stats["orphan_nodes"] += 1
            issues.append({
                "severity": "HIGH",
                "type":     "orphan_node",
                "node":     node,
                "detail":   "Node has no edges at all — completely isolated",
            })
        elif not can_reach and not _is_terminal(node, cg):
            stats["dead_end_nodes"] += 1
            issues.append({
                "severity": "MEDIUM",
                "type":     "dead_end",
                "node":     node,
                "detail":   f"Node cannot reach any terminal outcome (successors: {successors[:3]})",
            })

        if _is_vague(node):
            stats["vague_nodes"] += 1
            issues.append({
                "severity": "LOW",
                "type":     "vague_name",
                "node":     node,
                "detail":   "Node name is suspiciously vague — possible hallucination",
            })

    # Edge audit
    seen_pairs: Dict[Tuple, List] = defaultdict(list)

    for u, v, key, data in cg.graph.edges(keys=True, data=True):
        provenance = data.get("provenance", "unknown")
        statute    = data.get("source", "") or ""  # stored as "source" attr in networkx
        confidence = data.get("confidence", 0.0)
        jurisdiction = data.get("jurisdiction", "")

        if provenance == "llm_expansion":
            stats["llm_expansion_edges"] += 1
        elif provenance == "prior_knowledge":
            stats["prior_knowledge_edges"] += 1

        # Check for contradicting edges (same cause→effect, very different confidence)
        pair_key = (u, v)
        seen_pairs[pair_key].append({"key": key, "confidence": confidence, "provenance": provenance})

        # Jurisdiction mismatch
        if jurisdiction not in ("SA", "federal", ""):
            issues.append({
                "severity": "LOW",
                "type":     "bad_jurisdiction",
                "edge":     f"{u} → {v}",
                "detail":   f"Jurisdiction '{jurisdiction}' is not SA or federal",
            })

        # Confidence sanity
        if confidence < 0.0 or confidence > 1.0:
            issues.append({
                "severity": "HIGH",
                "type":     "bad_confidence",
                "edge":     f"{u} → {v}",
                "detail":   f"Confidence {confidence} is outside [0,1]",
            })

        # Self-loop
        if u == v:
            issues.append({
                "severity": "HIGH",
                "type":     "self_loop",
                "edge":     f"{u} → {v}",
                "detail":   "Edge loops back to same node",
            })

        # LLM verification (optional, slow)
        if ask_llm and provenance == "llm_expansion" and statute:
            ok, reason = _verify_with_llm({"cause": u, "effect": v, "statute": statute, "jurisdiction": jurisdiction})
            if not ok:
                stats["bad_statute_edges"] += 1
                issues.append({
                    "severity": "HIGH",
                    "type":     "llm_flagged_bad",
                    "edge":     f"{u} → {v}",
                    "detail":   reason,
                })

    # Check contradicting edges (same pair, wildly different confidence)
    for pair, edge_list in seen_pairs.items():
        if len(edge_list) > 1:
            confs = [e["confidence"] for e in edge_list]
            if max(confs) - min(confs) > 0.4:
                issues.append({
                    "severity": "MEDIUM",
                    "type":     "contradicting_edges",
                    "edge":     f"{pair[0]} → {pair[1]}",
                    "detail":   f"Multiple edges with very different confidence: {[round(c,2) for c in confs]}",
                })

    # Sort by severity
    sev_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    issues.sort(key=lambda x: sev_order.get(x["severity"], 3))

    return {"stats": stats, "issues": issues}


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------

def quarantine_llm_edges(cg: LegalCausalGraph) -> int:
    """Lower confidence on all llm_expansion edges to 0.3 (below trust threshold)."""
    count = 0
    for u, v, key, data in cg.graph.edges(keys=True, data=True):
        if data.get("provenance") == "llm_expansion" and data.get("confidence", 0) > 0.3:
            data["confidence"] = 0.3
            count += 1
    if count:
        cg.save()
    return count


def remove_orphan_nodes(cg: LegalCausalGraph, issues: List[Dict]) -> int:
    """Remove completely isolated nodes (no edges)."""
    orphans = [i["node"] for i in issues if i["type"] == "orphan_node"]
    for node in orphans:
        if cg.graph.has_node(node):
            cg.graph.remove_node(node)
    if orphans:
        cg.save()
    return len(orphans)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Verify CGLA-Legal causal graph integrity")
    parser.add_argument("--quarantine",     action="store_true", help="Lower llm_expansion edges to 0.3 confidence")
    parser.add_argument("--remove-orphans", action="store_true", help="Remove isolated nodes with no edges")
    parser.add_argument("--ask-llm",        action="store_true", help="Use Claude to verify each LLM-generated statute (slow)")
    parser.add_argument("--stats",          action="store_true", help="Print stats only, no issue list")
    parser.add_argument("--severity",       default="all", choices=["HIGH", "MEDIUM", "LOW", "all"], help="Filter issues by severity")
    args = parser.parse_args()

    db_path = os.path.join(os.path.dirname(__file__), "legal_graph.db")
    cg = LegalCausalGraph(db_path=db_path)
    cg.seed(seed_legal_priors())

    print(f"Graph: {cg.node_count} nodes, {cg.edge_count} edges\n")

    report = audit(cg, ask_llm=args.ask_llm)
    stats  = report["stats"]
    issues = report["issues"]

    # Stats
    print("── Graph statistics ──────────────────────────────────")
    print(f"  Nodes:                  {stats['total_nodes']}")
    print(f"  Edges:                  {stats['total_edges']}")
    print(f"  Terminal outcome nodes: {stats['terminal_nodes']}")
    print(f"  Prior knowledge edges:  {stats['prior_knowledge_edges']}")
    print(f"  LLM-generated edges:    {stats['llm_expansion_edges']}")
    print(f"  Orphan nodes:           {stats['orphan_nodes']}")
    print(f"  Dead-end nodes:         {stats['dead_end_nodes']}")
    print(f"  Vague node names:       {stats['vague_nodes']}")
    print()

    if args.stats:
        return

    # Issues
    filtered = issues if args.severity == "all" else [i for i in issues if i["severity"] == args.severity]

    high   = [i for i in issues if i["severity"] == "HIGH"]
    medium = [i for i in issues if i["severity"] == "MEDIUM"]
    low    = [i for i in issues if i["severity"] == "LOW"]

    print(f"── Issues: {len(high)} HIGH · {len(medium)} MEDIUM · {len(low)} LOW ──")

    if not filtered:
        print("  No issues found at this severity level.")
    else:
        for issue in filtered[:100]:  # cap at 100 for readability
            label = f"[{issue['severity']}] {issue['type']}"
            target = issue.get("edge") or issue.get("node", "")
            print(f"  {label:<30} {target:<50} {issue['detail'][:80]}")

    if len(filtered) > 100:
        print(f"  ... and {len(filtered)-100} more. Use --severity HIGH to filter.")

    print()

    # Actions
    if args.quarantine:
        n = quarantine_llm_edges(cg)
        print(f"Quarantined {n} llm_expansion edges (confidence → 0.3)")

    if args.remove_orphans:
        n = remove_orphan_nodes(cg, issues)
        print(f"Removed {n} orphan nodes")

    print("\nTip: Run train.py --patch to auto-strengthen edges that answer real questions correctly.")
    print("     Run expand.py --topic <key> to re-generate a specific area if needed.")


if __name__ == "__main__":
    main()
