"""Graph lint for CGLA-Legal.

Checks the seeded causal graph for structural problems that are hard to spot
by eye but cause silent failures in production:

  - cause nodes with no outgoing edges (dead facts)
  - cause nodes that never reach a terminal outcome (dead-end facts)
  - terminal outcome nodes that have no incoming edges (unreachable outcomes)
  - edges whose effect is a terminal suffix but is still used as a cause
    (terminal used as intermediate — usually a naming bug)
  - duplicate edges with conflicting metadata
  - conjunction gates whose prerequisites are dead-end facts

Exit code 0 if no problems found, 1 otherwise.
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Set, Tuple

import networkx as nx

from causal_graph import LegalCausalGraph
from seed import seed_legal_priors

DB_PATH = os.path.join(os.path.dirname(__file__), "legal_graph.db")


def load_graph(refresh: bool = False) -> LegalCausalGraph:
    cg = LegalCausalGraph(db_path=DB_PATH)
    if refresh or cg.edge_count == 0:
        cg.seed(seed_legal_priors())
    return cg


def _out_degree(cg: LegalCausalGraph, node: str) -> int:
    """Out-degree, or 0 for a node that is not in the digraph at all.

    Do NOT inline this as `cg.graph.out_degree(node) == 0`. For a node missing
    from a MultiDiGraph that call returns an empty *view*, not an int, and
    `[] == 0` is False — so the guard silently fails open and the caller walks
    on into nx.descendants(), which raises. A fact used only as a conjunction
    gate prerequisite (e.g. weekly_rent_not_stated) is exactly that case.
    """
    if node not in cg.graph:
        return 0
    return cg.graph.out_degree(node)


def _reachable_from(cg: LegalCausalGraph, start: str) -> Set[str]:
    """Return all nodes reachable from `start` via regular edges only."""
    if start not in cg.graph:
        return set()
    return nx.descendants(cg.graph, start)


def _leads_to_terminal(cg: LegalCausalGraph, node: str) -> bool:
    """True if any node reachable from `node` is a terminal outcome."""
    return any(cg._is_terminal_outcome(n) for n in _reachable_from(cg, node))


def lint_graph(cg: LegalCausalGraph) -> List[Dict[str, any]]:
    """Return a list of issue dicts."""
    issues: List[Dict[str, any]] = []

    # -- 1. cause nodes (all_cause_nodes) with no outgoing edges at all --
    causes = cg.all_cause_nodes()
    for node in causes:
        if _out_degree(cg, node) == 0 and not any(
            node in gate["requires_all"] for gate in cg._conjunction_gates
        ):
            issues.append({
                "severity": "error",
                "type": "isolated_cause",
                "node": node,
                "message": "fact node is listed as a cause but has no outgoing edges and is not used in any conjunction gate",
            })

    # -- 2. cause nodes that never reach a terminal outcome --
    for node in causes:
        if _out_degree(cg, node) == 0:
            continue  # already reported above
        if not _leads_to_terminal(cg, node):
            # Check if it only leads to gates that *do* lead to terminal
            gate_effects = {
                gate["effect"]
                for gate in cg._conjunction_gates
                if node in gate["requires_all"]
            }
            if not any(_leads_to_terminal(cg, eff) for eff in gate_effects):
                issues.append({
                    "severity": "warning",
                    "type": "dead_end_cause",
                    "node": node,
                    "message": "fact node has outgoing edges but none reach a terminal outcome",
                })

    # -- 3. terminal outcome nodes with no incoming edges --
    for node in cg.graph.nodes():
        if cg._is_terminal_outcome(node) and cg.graph.in_degree(node) == 0:
            issues.append({
                "severity": "warning",
                "type": "orphan_terminal",
                "node": node,
                "message": "terminal outcome node has no incoming edges",
            })

    # -- 4. terminal suffix used as a cause (suggests a naming bug) --
    for node in cg.graph.nodes():
        if cg._is_terminal_outcome(node) and cg.graph.out_degree(node) > 0:
            issues.append({
                "severity": "error",
                "type": "terminal_as_intermediate",
                "node": node,
                "message": "node has a terminal suffix but is also used as a cause (likely a naming bug)",
            })

    # -- 5. duplicate edges with conflicting metadata --
    seen: Dict[Tuple[str, str, str], List[Dict]] = defaultdict(list)
    for u, v, key, data in cg.graph.edges(keys=True, data=True):
        seen[(u, v, key)].append(data)
    for (u, v, key), datas in seen.items():
        if len(datas) > 1:
            issues.append({
                "severity": "error",
                "type": "duplicate_edge",
                "edge": f"{u} -> {v} [{key}]",
                "count": len(datas),
                "message": "multiple edges between the same cause/effect/condition",
            })
        else:
            data = datas[0]
            # Edge that claims to be verified but has no statute/source
            if data.get("verified") and not (data.get("statute") or data.get("source")):
                issues.append({
                    "severity": "warning",
                    "type": "verified_without_source",
                    "edge": f"{u} -> {v} [{key}]",
                    "message": "edge is marked verified but has no statute/source citation",
                })

    # -- 6. conjunction gates whose prerequisites are dead-end --
    for gate in cg._conjunction_gates:
        effect = gate["effect"]
        for req in gate["requires_all"]:
            if not _leads_to_terminal(cg, req) and req not in causes:
                issues.append({
                    "severity": "warning",
                    "type": "gate_prerequisite_dead",
                    "gate": effect,
                    "prerequisite": req,
                    "message": f"conjunction gate prerequisite '{req}' does not lead to any terminal outcome",
                })
        # Gate effect should itself be terminal or lead to one
        if not cg._is_terminal_outcome(effect) and not _leads_to_terminal(cg, effect):
            issues.append({
                "severity": "warning",
                "type": "gate_effect_dead",
                "gate": effect,
                "message": "conjunction gate effect is not terminal and does not lead to a terminal outcome",
            })

    return issues


def print_report(issues: List[Dict[str, any]]) -> int:
    if not issues:
        print("✓ No graph lint issues found.")
        return 0

    errors = [i for i in issues if i["severity"] == "error"]
    warnings = [i for i in issues if i["severity"] == "warning"]

    print(f"\nGraph lint: {len(errors)} error(s), {len(warnings)} warning(s)\n")
    for i in issues:
        marker = "✗" if i["severity"] == "error" else "⚠"
        print(f"{marker} [{i['type']}] {i.get('node') or i.get('edge') or i.get('gate')}")
        print(f"    {i['message']}")
    print()
    return 1 if errors else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Lint the CGLA-Legal causal graph")
    parser.add_argument("--refresh", action="store_true", help="Re-seed the graph from seed.py before linting")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of human-readable report")
    args = parser.parse_args()

    cg = load_graph(refresh=args.refresh)
    issues = lint_graph(cg)

    if args.json:
        print(json.dumps({
            "ok": not any(i["severity"] == "error" for i in issues),
            "error_count": sum(1 for i in issues if i["severity"] == "error"),
            "warning_count": sum(1 for i in issues if i["severity"] == "warning"),
            "issues": issues,
            "graph": {"nodes": cg.node_count, "edges": cg.edge_count},
        }, indent=2, default=str))
        return 0 if not any(i["severity"] == "error" for i in issues) else 1

    return print_report(issues)


if __name__ == "__main__":
    sys.exit(main())
