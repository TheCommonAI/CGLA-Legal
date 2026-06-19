"""Legal feedback loop: connects environment, agent, and causal graph.

Key difference from code CGLA:
  - Feedback is not "did it run" — it is "does this outcome match the statute"
  - The oracle (LegalEnvironment) encodes ground truth from statute text
  - Edge updates use the fact nodes (causes) and outcome (effect) from the scenario
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from causal_graph import LegalCausalGraph
from legal_agent import LegalAgent
from legal_environment import LegalEnvironment, LegalObservation


class LegalFeedbackLoop:
    """Orchestrates the perceive-predict-evaluate-learn cycle for legal reasoning.

    Each trial:
      1. Agent receives a fact pattern (state).
      2. Agent predicts the legal outcome via graph traversal.
      3. Oracle evaluates the prediction against statute.
      4. Graph edges are strengthened (correct) or weakened (wrong).
      5. New edges are added for unrecognised causal paths.
    """

    def __init__(
        self,
        env: LegalEnvironment,
        cg: LegalCausalGraph,
        agent: LegalAgent,
    ):
        self.env = env
        self.cg = cg
        self.agent = agent
        self.trial_log: List[Dict[str, Any]] = []
        self.trial_count = 0

    def run_single_trial(self) -> Dict[str, Any]:
        """Execute one full fact-predict-evaluate-learn cycle."""
        self.trial_count += 1
        state = self.env.get_state()

        predicted_outcome = self.agent.predict_outcome(state)
        observation: LegalObservation = self.env.step(predicted_outcome)

        prev_edge_count = self.cg.edge_count

        jurisdiction = state.get("jurisdiction", "SA")
        facts = state.get("facts", [])
        actual_outcome = observation.actual_outcome
        causal_edges = observation.causal_edges  # list of (cause, effect) direct pairs

        # causal_edges: list of (cause, effect) tuples — direct legal relationships only.
        # Using direct pairs (not flat consecutive list) prevents spurious edges.
        condition = state.get("area")

        if observation.outcome_correct:
            # Strengthen every direct edge in the oracle causal path
            for cause, effect in causal_edges:
                self.cg.strengthen_edge(cause, effect, condition)
        else:
            # Weaken edges that led to the wrong prediction
            for fact in facts:
                edges = self.cg.get_edges_for_fact(
                    fact, jurisdiction, state.get("as_of")
                )
                for edge in edges:
                    if edge["effect"] == predicted_outcome:
                        self.cg.weaken_edge(fact, predicted_outcome, condition)

            # Add and strengthen the correct direct causal edges
            for cause, effect in causal_edges:
                self.cg.add_edge(
                    cause=cause,
                    effect=effect,
                    condition=condition,
                    provenance="trial_verified",
                    jurisdiction=jurisdiction,
                    source=observation.source_statute,
                )
                self.cg.strengthen_edge(cause, effect, condition)

        self.cg.save()

        graph_delta = {"new_edges": self.cg.edge_count - prev_edge_count}

        record = {
            "trial_id": self.trial_count,
            "scenario_id": observation.scenario_id,
            "area": observation.area,
            "jurisdiction": jurisdiction,
            "facts": facts,
            "predicted": predicted_outcome,
            "actual": actual_outcome,
            "correct": observation.outcome_correct,
            "causal_edges": causal_edges,
            "graph_delta": graph_delta,
            "timestamp": datetime.now().isoformat(),
        }
        self.trial_log.append(record)
        self.env.advance_scenario()
        return record

    def run_trials(self, n: int) -> List[Dict[str, Any]]:
        records = []
        for _ in range(n):
            records.append(self.run_single_trial())
        return records

    def accuracy(self) -> float:
        if not self.trial_log:
            return 0.0
        return sum(1 for r in self.trial_log if r["correct"]) / len(self.trial_log)

    def accuracy_last_n(self, n: int = 50) -> float:
        recent = self.trial_log[-n:]
        if not recent:
            return 0.0
        return sum(1 for r in recent if r["correct"]) / len(recent)
