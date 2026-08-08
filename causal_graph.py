"""Temporally-bounded causal graph for legal reasoning.

Extends the base CGLA causal graph with:
  - valid_from / valid_until fields on every edge (ISO date strings)
  - jurisdiction field (e.g. "SA", "federal")
  - source field (statute section or case citation)
  - temporal filtering so the graph only activates edges current on a given date
  - conjunction gates: AND-logic so outcomes requiring multiple conditions
    (e.g. financial_eligibility_met AND matter_within_legal_aid_scope → legal_aid_eligible)
    are modelled correctly without spurious edges

This is the key architectural contribution: temporally-bounded causal graphs
for legal reasoning. Laws change; an edge verified against a 2019 statute may
be wrong in 2025.
"""

import json
import sqlite3
from datetime import date, datetime
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

import networkx as nx


class LegalCausalGraph:
    """Directed causal graph for legal reasoning backed by SQLite + NetworkX.

    Every edge carries:
      confidence     — 0.0–1.0, updated via trial
      trial_count    — number of trials that updated this edge
      last_updated   — ISO timestamp
      provenance     — prior_knowledge | trial_verified | statute_parsed
      valid_from     — ISO date string when this rule became effective
      valid_until    — ISO date string when this rule was repealed (None = still current)
      jurisdiction   — "SA" | "federal" | "VIC" etc.
      source         — statute section or case citation
    """

    def __init__(self, db_path: str = "legal_graph.db"):
        self.db_path = db_path
        self.graph = nx.MultiDiGraph()
        # Conjunction gates: frozenset(prerequisites) → list of effects
        # These are AND-gates: ALL prerequisites must be in the derived fact set
        # before the gate fires. Stored separately — not in the edge graph.
        self._conjunction_gates: List[Dict] = []
        self._init_db()
        self._load_graph()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS graph_store (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    data TEXT NOT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    def _load_graph(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "SELECT data FROM graph_store WHERE name = 'main' ORDER BY id DESC LIMIT 1"
            )
            row = cur.fetchone()
            if row:
                data = json.loads(row[0])
                self.graph = nx.node_link_graph(data, multigraph=True, directed=True)
            else:
                self.graph = nx.MultiDiGraph()

            # Load conjunction gates separately
            cur2 = conn.execute(
                "SELECT data FROM graph_store WHERE name = 'conjunction_gates' ORDER BY id DESC LIMIT 1"
            )
            row2 = cur2.fetchone()
            if row2:
                self._conjunction_gates = json.loads(row2[0])

    def save(self) -> None:
        data = nx.node_link_data(self.graph)
        with sqlite3.connect(self.db_path) as conn:
            # Ensure name column has a unique index so INSERT OR REPLACE works
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_graph_store_name ON graph_store(name)"
            )
            conn.execute(
                "INSERT OR REPLACE INTO graph_store (name, data) VALUES (?, ?)",
                ("main", json.dumps(data)),
            )
            conn.execute(
                "INSERT OR REPLACE INTO graph_store (name, data) VALUES (?, ?)",
                ("conjunction_gates", json.dumps(self._conjunction_gates)),
            )
            conn.commit()

    def add_conjunction_edge(
        self,
        requires_all: List[str],
        effect: str,
        provenance: str = "prior_knowledge",
        valid_from: Optional[str] = None,
        valid_until: Optional[str] = None,
        jurisdiction: Optional[str] = "SA",
        source: Optional[str] = None,
        confidence: float = 0.8,
    ) -> None:
        """Add an AND-gate causal edge.

        The gate fires only when ALL nodes in requires_all are present in the
        derived fact set. Stored separately from the regular edge graph to avoid
        spurious traversal paths.

        Example: legal_aid_eligible requires BOTH financial_eligibility_met AND
        matter_within_legal_aid_scope — modelled here as a conjunction edge.
        """
        gate = {
            "requires_all": sorted(requires_all),
            "effect": effect,
            "provenance": provenance,
            "valid_from": valid_from,
            "valid_until": valid_until,
            "jurisdiction": jurisdiction,
            "source": source,
            "confidence": confidence,
            "trial_count": 0,
        }
        # Deduplicate: don't add if identical gate already exists
        for existing in self._conjunction_gates:
            if (sorted(existing["requires_all"]) == sorted(requires_all)
                    and existing["effect"] == effect):
                return
        self._conjunction_gates.append(gate)

    def _edge_valid_on(self, edge_data: Dict, as_of: str) -> bool:
        """Return True if edge is temporally valid on the given ISO date."""
        valid_from = edge_data.get("valid_from")
        valid_until = edge_data.get("valid_until")
        if valid_from and as_of < valid_from:
            return False
        if valid_until and as_of > valid_until:
            return False
        return True

    def get_relevant_subgraph(
        self,
        state: Dict[str, Any],
        as_of: Optional[str] = None,
    ) -> nx.MultiDiGraph:
        """Return edges matching jurisdiction and temporal validity.

        Args:
            state: Fact pattern dict containing at minimum 'jurisdiction'.
            as_of: ISO date string (YYYY-MM-DD). Defaults to today.
        """
        if as_of is None:
            as_of = date.today().isoformat()

        jurisdiction = state.get("jurisdiction", "SA")
        subgraph = nx.MultiDiGraph()

        for u, v, key, data in self.graph.edges(keys=True, data=True):
            edge_jurisdiction = data.get("jurisdiction")
            # Include if jurisdiction matches or edge has no jurisdiction constraint
            if edge_jurisdiction and edge_jurisdiction != jurisdiction:
                continue
            if not self._edge_valid_on(data, as_of):
                continue
            subgraph.add_edge(u, v, key=key, **data)

        return subgraph

    def add_edge(
        self,
        cause: str,
        effect: str,
        condition: Optional[str],
        provenance: str = "trial_verified",
        valid_from: Optional[str] = None,
        valid_until: Optional[str] = None,
        jurisdiction: Optional[str] = "SA",
        source: Optional[str] = None,
        statute: Optional[str] = None,
        verified: Optional[bool] = None,
    ) -> None:
        """Add a new legal causal edge."""
        key = condition or "none"
        # Accept either 'statute' or legacy 'source' for the statute reference
        statute_ref = statute or source
        # "verified" drives the "statute-verified path" vs "indicative" badge
        # shown on every answer — it must mean an edge was individually
        # checked against real legislation text (verify_citations.py, or a
        # human), never inferred from provenance/statute-presence alone.
        # It used to default True for ANY prior_knowledge edge and for any
        # statute_parsed edge with a citation string attached — i.e. for
        # essentially every edge in the graph, including ones later found to
        # cite the wrong section entirely (Legal Services Commission Act
        # s.26, the Equal Opportunity Act mis-citations). Those were showing
        # the green checkmark the whole time they were wrong. Now False
        # unless explicitly passed True by the caller.
        verified_val = bool(verified) if verified is not None else False
        if not self.graph.has_edge(cause, effect, key=key):
            self.graph.add_edge(
                cause,
                effect,
                key=key,
                condition=condition,
                confidence=0.3,
                trial_count=1,
                last_updated=datetime.now().isoformat(),
                provenance=provenance,
                valid_from=valid_from,
                valid_until=valid_until,
                jurisdiction=jurisdiction,
                statute=statute_ref,
                verified=verified_val,
            )
            if cause not in self.graph:
                self.graph.add_node(cause, node_type="legal_fact")
            if effect not in self.graph:
                self.graph.add_node(effect, node_type="legal_outcome")
        else:
            existing = self.graph.edges[cause, effect, key]
            if existing.get("provenance") == "prior_knowledge" and provenance in (
                "trial_verified", "statute_parsed"
            ):
                existing["provenance"] = provenance
                existing["trial_count"] = existing.get("trial_count", 0) + 1

    def strengthen_edge(self, cause: str, effect: str, condition: Optional[str]) -> None:
        key = condition or "none"
        if self.graph.has_edge(cause, effect, key=key):
            data = self.graph.edges[cause, effect, key]
            data["confidence"] = min(1.0, data.get("confidence", 0.0) + 0.05)
            data["trial_count"] = data.get("trial_count", 0) + 1
            data["last_updated"] = datetime.now().isoformat()

    def weaken_edge(self, cause: str, effect: str, condition: Optional[str]) -> None:
        key = condition or "none"
        if self.graph.has_edge(cause, effect, key=key):
            data = self.graph.edges[cause, effect, key]
            data["confidence"] = max(0.0, data.get("confidence", 0.0) - 0.1)
            data["trial_count"] = data.get("trial_count", 0) + 1
            data["last_updated"] = datetime.now().isoformat()

    def migrate_verified_field(self) -> int:
        """Ensure every edge has an explicit verified field, defaulting to
        False. Not called anywhere in the current codebase — kept only so a
        future caller doesn't have to write this from scratch. Deliberately
        does NOT infer True from provenance/statute-presence: that was the
        exact bug in add_edge()'s old default, which made ~127 unverified
        edges display the "statute-verified" badge. Only mark_verified()
        (an individual, per-edge check) should ever set True.
        """
        count = 0
        for u, v, key, data in self.graph.edges(keys=True, data=True):
            if "verified" not in data:
                data["verified"] = False
            count += 1
        self.save()
        return count

    def mark_verified(self, cause: str, effect: str, condition: Optional[str], statute_citation: str) -> None:
        """Promote an edge to verified with an attached statute citation."""
        key = condition or "none"
        if self.graph.has_edge(cause, effect, key=key):
            data = self.graph.edges[cause, effect, key]
            data["verified"] = True
            data["statute"] = statute_citation
            data["provenance"] = "statute_parsed"
            data["last_updated"] = datetime.now().isoformat()
            self.save()

    def get_edge_confidence(self, cause: str, effect: str, condition: Optional[str]) -> float:
        key = condition or "none"
        if self.graph.has_edge(cause, effect, key=key):
            return self.graph.edges[cause, effect, key].get("confidence", 0.0)
        return 0.0

    def all_cause_nodes(self) -> Set[str]:
        """Every node that appears as a cause of a regular edge or a conjunction
        gate prerequisite — the full valid "fact vocabulary" for the graph."""
        nodes: Set[str] = {u for u, _v in self.graph.edges()}
        for gate in self._conjunction_gates:
            nodes.update(gate["requires_all"])
        return nodes

    def get_all_edges(self) -> List[Dict[str, Any]]:
        edges = []
        for u, v, key, data in self.graph.edges(keys=True, data=True):
            edges.append({"cause": u, "effect": v, "key": key, **data})
        return edges

    def get_edges_for_fact(
        self,
        fact: str,
        jurisdiction: str = "SA",
        as_of: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return all outgoing edges from a fact node valid on the given date."""
        if as_of is None:
            as_of = date.today().isoformat()

        results = []
        for _, v, key, data in self.graph.out_edges(fact, keys=True, data=True):
            if not self._edge_valid_on(data, as_of):
                continue
            edge_jur = data.get("jurisdiction")
            if edge_jur and edge_jur != jurisdiction:
                continue
            results.append({
                "effect": v,
                "key": key,
                "confidence": data.get("confidence", 0.0),
                "trial_count": data.get("trial_count", 0),
                "statute": data.get("statute") or data.get("source"),
                "jurisdiction": data.get("jurisdiction"),
                "valid_from": data.get("valid_from"),
                "valid_until": data.get("valid_until"),
                "provenance": data.get("provenance"),
                "verified": data.get("verified", False),
            })
        return results

    # Suffixes that mark a node as a terminal legal outcome
    TERMINAL_SUFFIXES = (
        "_eligible", "_ineligible", "_invalid", "_valid", "_liable",
        "_entitled", "_dismissed", "_breach", "_granted", "_denied",
        "_unlawful", "_unfair", "_periodic", "_immediately",
        "_out_of_time", "_compensation",
        # Consumer / debt / employment / family violence outcomes
        "_remedy", "_refund", "_owed", "_barred",
        "_offence_committed", "_excluded_from_home",
        "_right_exists", "_apply_to_tribunal",
        "_petition_for_bankruptcy", "_not_discharged_by_bankruptcy",
        # Wills / criminal / social security
        "_revoked", "_intestacy", "_raised", "_committed",
        "_responsible", "_premature", "_available", "_requestable",
        "_reduced", "_suspended", "_applied",
        # Additional terminal outcomes not covered above
        "_contacting_victim",        # respondent_prohibited_from_contacting_victim
        "_cannot_deal_with_estate",  # executor_cannot_deal_with_estate
        "_within_6_months",          # tenant_right_to_terminate_within_6_months
        "_demand_unlawful",          # key_money_demand_unlawful
        "_not_apply",                # rta_does_not_apply (boarder/lodger)
        "_despite_sale",             # tenancy_continues_despite_sale
        "_without_written_agreement", # tenancy_valid_without_written_agreement
        "_rule_explained",           # general "what's the rule" answers (payment cutoffs, deadlines)
        "_in_breach",               # landlord_in_breach and similar intermediate-but-terminal outcomes
        "_excluded_from_acl",        # private/non-business sales fall outside consumer guarantees
        "_special_circumstances_required", # reversed bail presumption (DV intervention order breach)
        "_may_be_reasonable",           # public holiday work request may be reasonable under the NES
        "_is_an_offence",               # refusing a compulsory breath/drug test
        "_needed",                      # decisive facts missing — the system should ask, not conclude (clarification_needed)
        "_may_be_eligible",             # provisional eligibility screens (e.g. legal aid)
        # Dividing fences (Fences Act 1975 SA). Note what is NOT here:
        # fencing_proposal_deemed_agreed is deliberately non-terminal so BFS
        # continues through it to fencing_work_may_proceed — s.7 deeming is a
        # step in the reasoning, not the answer the user wanted.
        "_recoverable",                 # covers "..._not_recoverable" too — both are outcomes
        "_may_proceed",
        "_apply_to_court",
        "_agreement_or_court",
        "_presumed",
        "_extinguished",
        "_affixed_to_land",
        "_contribution",                # tenant_liable_for_{no,quarter,half,full}_fencing_contribution
    )

    def _is_terminal_outcome(self, node: str) -> bool:
        """Return True if this node name represents a final legal outcome."""
        return any(node.endswith(s) for s in self.TERMINAL_SUFFIXES)

    def traverse_causal_chain(
        self,
        facts: List[str],
        jurisdiction: str = "SA",
        as_of: Optional[str] = None,
        min_confidence: float = 0.3,
    ) -> Dict[str, Any]:
        """Traverse the graph from a set of facts to derive legal outcomes.

        Handles both regular edges (OR-logic) and conjunction gates (AND-logic).
        Conjunction gates fire only when ALL required nodes are in the derived set.

        Args:
            facts: List of fact strings present in the current scenario.
            jurisdiction: Jurisdiction to filter edges by.
            as_of: ISO date for temporal validity check.
            min_confidence: Minimum edge confidence to follow.

        Returns:
            Dict with 'outcomes', 'causal_path', and 'confidence'.
        """
        if as_of is None:
            as_of = date.today().isoformat()

        visited: Set[str] = set(facts)
        queue: List[str] = list(facts)
        causal_path: List[Dict] = []
        outcomes: List[str] = []
        path_confidences: List[float] = []

        while queue:
            current = queue.pop(0)
            edges = self.get_edges_for_fact(current, jurisdiction, as_of)

            for edge in edges:
                if edge["confidence"] < min_confidence:
                    continue
                effect = edge["effect"]
                if effect in visited:
                    continue
                visited.add(effect)
                queue.append(effect)
                path_confidences.append(edge["confidence"])
                causal_path.append({
                    "cause": current,
                    "effect": effect,
                    "confidence": edge["confidence"],
                    "statute": edge.get("statute") or edge.get("source"),
                    "jurisdiction": edge.get("jurisdiction"),
                    "verified": edge.get("verified", False),
                })
                if self._is_terminal_outcome(effect):
                    outcomes.append(effect)

            # Check conjunction gates: fire if ALL prerequisites now in visited
            for gate in self._conjunction_gates:
                effect = gate["effect"]
                if effect in visited:
                    continue
                if gate["confidence"] < min_confidence:
                    continue
                gate_jur = gate.get("jurisdiction")
                if gate_jur and gate_jur != jurisdiction:
                    continue
                if not self._edge_valid_on(gate, as_of):
                    continue
                if all(req in visited for req in gate["requires_all"]):
                    visited.add(effect)
                    queue.append(effect)
                    path_confidences.append(gate["confidence"])
                    gate_label = " AND ".join(gate["requires_all"])
                    causal_path.append({
                        "cause": f"[{gate_label}]",
                        "effect": effect,
                        "confidence": gate["confidence"],
                        "statute": gate.get("statute") or gate.get("source"),
                        "jurisdiction": gate.get("jurisdiction"),
                        "verified": gate.get("verified", False),
                    })
                    if self._is_terminal_outcome(effect):
                        outcomes.append(effect)

        overall_confidence = (
            sum(path_confidences) / len(path_confidences) if path_confidences else 0.0
        )

        unverified_count = sum(1 for step in causal_path if not step.get("verified", False))
        path_verified = bool(causal_path) and unverified_count == 0

        frontier = list(visited - set(facts) - set(outcomes))

        return {
            "outcomes": list(dict.fromkeys(outcomes)),
            "causal_path": causal_path,
            "confidence": overall_confidence,
            "path_verified": path_verified,
            "unverified_count": unverified_count,
            "frontier": frontier,
        }

    def _sibling_condition_nodes(self, facts: List[str], jurisdiction: str, as_of: str) -> Set[str]:
        """Return cause-nodes that share a 'condition' tag with an edge already
        reachable from `facts` — i.e. other facts from the same legal scenario
        that haven't been mentioned yet (e.g. other legal_aid_application facts
        when one has already been given)."""
        conditions: Set[str] = set()
        for fact in facts:
            for edge in self.get_edges_for_fact(fact, jurisdiction, as_of):
                key = edge.get("key")
                if key and key != "none":
                    conditions.add(key)

        siblings: Set[str] = set()
        if not conditions:
            return siblings
        for u, _, key, data in self.graph.edges(keys=True, data=True):
            if key in conditions and not self._edge_valid_on(data, as_of):
                continue
            if key in conditions:
                edge_jur = data.get("jurisdiction")
                if edge_jur and edge_jur != jurisdiction:
                    continue
                siblings.add(u)
        return siblings

    def suggest_missing_facts(
        self,
        facts: List[str],
        frontier: List[str],
        jurisdiction: str = "SA",
        as_of: Optional[str] = None,
        min_confidence: float = 0.3,
        max_suggestions: int = 3,
    ) -> List[Dict[str, Any]]:
        """Mechanically suggest fact(s) that, if also true, would move the
        traversal closer to (or all the way to) a terminal outcome.

        Two purely structural mechanisms, no LLM involved:
          1. Conjunction gates that are partially satisfied — name the missing
             prerequisite(s).
          2. Sibling facts from the same legal scenario (same edge 'condition'
             tag) whose own edges lead to a not-yet-reached terminal outcome.
        """
        if as_of is None:
            as_of = date.today().isoformat()

        visited = set(facts) | set(frontier)
        suggestions: List[Dict[str, Any]] = []

        # 1. Partially satisfied conjunction gates.
        for gate in self._conjunction_gates:
            if len(suggestions) >= max_suggestions:
                return suggestions
            effect = gate["effect"]
            if effect in visited:
                continue
            if gate["confidence"] < min_confidence:
                continue
            gate_jur = gate.get("jurisdiction")
            if gate_jur and gate_jur != jurisdiction:
                continue
            if not self._edge_valid_on(gate, as_of):
                continue
            requires_all = gate["requires_all"]
            missing = [r for r in requires_all if r not in visited]
            if 0 < len(missing) < len(requires_all):
                suggestions.append({
                    "missing_facts": missing,
                    "would_lead_to": effect,
                    "mechanism": "conjunction_gate",
                    "statute": gate.get("statute") or gate.get("source"),
                })

        # 2. One-hop lookahead via sibling facts from the same scenario.
        siblings = self._sibling_condition_nodes(facts, jurisdiction, as_of) - visited
        for sibling in siblings:
            if len(suggestions) >= max_suggestions:
                break
            for edge in self.get_edges_for_fact(sibling, jurisdiction, as_of):
                if edge["confidence"] < min_confidence:
                    continue
                effect = edge["effect"]
                if effect in visited:
                    continue
                suggestions.append({
                    "missing_facts": [sibling],
                    "would_lead_to": effect,
                    "mechanism": "direct_edge",
                    "statute": edge.get("statute"),
                })
                break

        return suggestions[:max_suggestions]

    def seed(self, edges: List[Dict[str, Any]]) -> None:
        """Seed regular edges. Conjunction gates (requires_all field) are handled separately."""
        for edge in edges:
            if "requires_all" in edge:
                # Conjunction gate — add via separate method
                self.add_conjunction_edge(
                    requires_all=edge["requires_all"],
                    effect=edge["effect"],
                    provenance=edge.get("provenance", "prior_knowledge"),
                    valid_from=edge.get("valid_from"),
                    valid_until=edge.get("valid_until"),
                    jurisdiction=edge.get("jurisdiction", "SA"),
                    source=edge.get("statute") or edge.get("source"),
                    confidence=edge.get("confidence", 0.8),
                )
                continue
            self.add_edge(
                cause=edge["cause"],
                effect=edge["effect"],
                condition=edge.get("condition"),
                provenance=edge.get("provenance", "prior_knowledge"),
                valid_from=edge.get("valid_from"),
                valid_until=edge.get("valid_until"),
                jurisdiction=edge.get("jurisdiction", "SA"),
                statute=edge.get("statute") or edge.get("source"),
                verified=edge.get("verified"),
            )
            key = edge.get("condition") or "none"
            if self.graph.has_edge(edge["cause"], edge["effect"], key=key):
                self.graph.edges[edge["cause"], edge["effect"], key]["confidence"] = edge.get(
                    "confidence", 0.5
                )
                self.graph.edges[edge["cause"], edge["effect"], key]["trial_count"] = 0
        self.save()

    @property
    def edge_count(self) -> int:
        return self.graph.number_of_edges()

    @property
    def node_count(self) -> int:
        return self.graph.number_of_nodes()
