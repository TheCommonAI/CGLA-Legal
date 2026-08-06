"""User feedback store for CGLA-Legal.

Every chat answer has a "Flag this answer" button. When submitted:

  wrong_outcome         → weakens edges that caused the bad outcome
                          AND strengthens edges toward the expected outcome
                          (if user provided one) — the graph self-corrects.
  should_be_answerable  → stored as a gap signal for manual graph expansion.
  incomplete / other    → stored for manual review only.
  law_changed           → stored; edges flagged for review.

All changes store the original confidence values so any action can be
fully reversed via reverse_feedback() without damaging the model.
"""

import json
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional


FEEDBACK_TYPES = {
    "wrong_outcome":        "Wrong outcome",
    "incomplete":           "Incomplete answer",
    "should_be_answerable": "Should be answerable (was outside scope)",
    "law_changed":          "Law has changed",
    "other":                "Other",
}


class FeedbackStore:

    def __init__(self, db_path: str = "legal_graph.db"):
        self.db_path = db_path
        self._init_table()

    # ------------------------------------------------------------------
    # DB setup
    # ------------------------------------------------------------------

    def _init_table(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_feedback (
                    id                INTEGER PRIMARY KEY AUTOINCREMENT,
                    question          TEXT    NOT NULL,
                    outcome           TEXT    NOT NULL,
                    feedback_type     TEXT    NOT NULL,
                    expected          TEXT    DEFAULT '',
                    expected_outcome  TEXT    DEFAULT '',
                    raw_facts         TEXT    DEFAULT '[]',
                    jurisdiction      TEXT    DEFAULT 'SA',
                    original_state    TEXT    DEFAULT '{}',
                    applied           INTEGER DEFAULT 0,
                    created_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            # Add columns that may be missing on existing DBs (safe to call on new DBs too)
            for col, definition in [
                ("expected_outcome", "TEXT DEFAULT ''"),
                ("original_state",   "TEXT DEFAULT '{}'"),
                # Answer context captured with the flag, so a reviewer can see
                # exactly what the user saw without having to reproduce it (the
                # entailment path is non-deterministic, so reproduction is not
                # guaranteed to show the same answer).
                ("causal_path",      "TEXT DEFAULT '[]'"),
                ("as_of",            "TEXT DEFAULT ''"),
                ("app_version",      "TEXT DEFAULT ''"),
            ]:
                try:
                    conn.execute(f"ALTER TABLE user_feedback ADD COLUMN {col} {definition}")
                except Exception:
                    pass  # Column already exists
            conn.commit()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def record(
        self,
        question: str,
        outcome: str,
        feedback_type: str,
        expected: str = "",
        expected_outcome: str = "",
        raw_facts: Optional[List[str]] = None,
        jurisdiction: str = "SA",
        causal_path: Optional[List[Dict]] = None,
        as_of: str = "",
        app_version: str = "",
    ) -> int:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO user_feedback
                    (question, outcome, feedback_type, expected, expected_outcome,
                     raw_facts, jurisdiction, causal_path, as_of, app_version)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    question,
                    outcome,
                    feedback_type,
                    expected or "",
                    expected_outcome or "",
                    json.dumps(raw_facts or []),
                    jurisdiction,
                    json.dumps(causal_path or []),
                    as_of or "",
                    app_version or "",
                ),
            )
            conn.commit()
            return cur.lastrowid

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_all(self, limit: int = 200) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                """
                SELECT id, question, outcome, feedback_type, expected,
                       expected_outcome, raw_facts, jurisdiction,
                       original_state, applied, created_at,
                       causal_path, as_of, app_version
                FROM user_feedback
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = cur.fetchall()
        return [
            {
                "id":               r[0],
                "question":         r[1],
                "outcome":          r[2],
                "feedback_type":    r[3],
                "expected":         r[4],
                "expected_outcome": r[5] or "",
                "raw_facts":        json.loads(r[6] or "[]"),
                "jurisdiction":     r[7],
                "original_state":   json.loads(r[8] or "{}"),
                "applied":          bool(r[9]),
                "created_at":       r[10],
                "causal_path":      json.loads(r[11] or "[]"),
                "as_of":            r[12] or "",
                "app_version":      r[13] or "",
                "type_label":       FEEDBACK_TYPES.get(r[3], r[3]),
            }
            for r in rows
        ]

    def get_by_id(self, feedback_id: int) -> Optional[Dict[str, Any]]:
        items = self.get_all(limit=10000)
        return next((i for i in items if i["id"] == feedback_id), None)

    def get_pending(self) -> List[Dict[str, Any]]:
        return [i for i in self.get_all() if not i["applied"]]

    def count_pending(self) -> int:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "SELECT COUNT(*) FROM user_feedback WHERE applied = 0"
            )
            return cur.fetchone()[0]

    def clear_all(self, cg) -> Dict[str, Any]:
        """Delete every feedback entry.

        Applied entries are reversed first so the graph is not left with
        feedback-driven changes that have no corresponding record.
        """
        items = self.get_all(limit=10000)
        applied_ids = [i["id"] for i in items if i["applied"]]
        for fid in applied_ids:
            self.reverse_feedback(fid, cg)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM user_feedback")
            conn.commit()

        return {"deleted": len(items), "reversed_first": len(applied_ids)}

    # ------------------------------------------------------------------
    # Apply feedback to graph — returns detailed change log
    # ------------------------------------------------------------------

    def apply_to_graph(self, feedback_id: int, cg) -> Dict[str, Any]:
        """Apply feedback to the causal graph. Stores original state for reversal.

        Returns:
            {
              "applied": bool,
              "changes": [{"fact": str, "edge": str, "old_conf": float, "new_conf": float, "action": str}],
              "summary": str   # human-readable description of what changed
            }
        """
        item = self.get_by_id(feedback_id)
        if not item:
            return {"applied": False, "changes": [], "summary": "Feedback not found."}
        if item["applied"]:
            return {"applied": False, "changes": [], "summary": "Already applied."}

        outcome         = item["outcome"]
        feedback_type   = item["feedback_type"]
        raw_facts       = item["raw_facts"]
        jurisdiction    = item["jurisdiction"]
        expected_outcome = item["expected_outcome"]

        changes: List[Dict[str, Any]] = []
        original_state: Dict[str, Any] = {}

        if feedback_type == "wrong_outcome" and raw_facts:
            # 1. Weaken the wrong edges
            for fact in raw_facts:
                edges = cg.get_edges_for_fact(fact, jurisdiction=jurisdiction)
                for edge in edges:
                    if edge["effect"] == outcome:
                        old_conf = cg.get_edge_confidence(fact, outcome, None)
                        original_state[f"{fact}→{outcome}"] = old_conf
                        cg.weaken_edge(fact, outcome, None)
                        new_conf = cg.get_edge_confidence(fact, outcome, None)
                        changes.append({
                            "fact":     fact,
                            "edge":     f"{fact} → {outcome}",
                            "old_conf": round(old_conf, 3),
                            "new_conf": round(new_conf, 3),
                            "action":   "weakened",
                        })

            # 2. Strengthen the correct edges (if user told us the expected outcome)
            if expected_outcome:
                for fact in raw_facts:
                    edges = cg.get_edges_for_fact(fact, jurisdiction=jurisdiction)
                    edge_effects = {e["effect"] for e in edges}
                    if expected_outcome in edge_effects:
                        # Edge exists — strengthen it
                        old_conf = cg.get_edge_confidence(fact, expected_outcome, None)
                        original_state[f"{fact}→{expected_outcome}"] = old_conf
                        cg.strengthen_edge(fact, expected_outcome, None)
                        new_conf = cg.get_edge_confidence(fact, expected_outcome, None)
                        changes.append({
                            "fact":     fact,
                            "edge":     f"{fact} → {expected_outcome}",
                            "old_conf": round(old_conf, 3),
                            "new_conf": round(new_conf, 3),
                            "action":   "strengthened",
                        })
                    else:
                        # Edge doesn't exist yet — create it with moderate starting confidence
                        cg.add_edge(
                            cause=fact,
                            effect=expected_outcome,
                            condition=None,
                            provenance="user_verified",
                            jurisdiction=jurisdiction,
                        )
                        cg.strengthen_edge(fact, expected_outcome, None)
                        new_conf = cg.get_edge_confidence(fact, expected_outcome, None)
                        original_state[f"{fact}→{expected_outcome}:new"] = True
                        changes.append({
                            "fact":     fact,
                            "edge":     f"{fact} → {expected_outcome}",
                            "old_conf": 0.0,
                            "new_conf": round(new_conf, 3),
                            "action":   "created",
                        })

            if changes:
                cg.save()

        # Build summary string
        weakened   = [c for c in changes if c["action"] == "weakened"]
        corrected  = [c for c in changes if c["action"] in ("strengthened", "created")]
        parts = []
        if weakened:
            parts.append(
                f"Weakened {len(weakened)} path(s) to '{outcome.replace('_',' ')}'"
            )
        if corrected:
            parts.append(
                f"strengthened {len(corrected)} path(s) to '{expected_outcome.replace('_',' ')}'"
            )
        summary = " · ".join(parts) if parts else "Stored for manual review."

        # Persist original state for reversal
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE user_feedback SET applied = 1, original_state = ? WHERE id = ?",
                (json.dumps(original_state), feedback_id),
            )
            conn.commit()

        return {"applied": True, "changes": changes, "summary": summary}

    # ------------------------------------------------------------------
    # Delete a feedback item
    # ------------------------------------------------------------------

    def delete_feedback(self, feedback_id: int, cg) -> Dict[str, Any]:
        """Delete a feedback item from the store.

        If it had been applied, reverse it first so the graph is not left in a
        feedback-driven state for a record that no longer exists.
        """
        item = self.get_by_id(feedback_id)
        if not item:
            return {"deleted": False, "summary": "Feedback not found."}

        if item["applied"]:
            reverse_result = self.reverse_feedback(feedback_id, cg)
            if not reverse_result.get("reversed"):
                return {"deleted": False, "summary": f"Could not reverse before delete: {reverse_result.get('summary', '')}"}

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM user_feedback WHERE id = ?", (feedback_id,))
            conn.commit()

        return {"deleted": True, "summary": "Feedback deleted."}

    # ------------------------------------------------------------------
    # Reverse a previously applied feedback item
    # ------------------------------------------------------------------

    def reverse_feedback(self, feedback_id: int, cg) -> Dict[str, Any]:
        """Undo a previously applied feedback item.

        Restores edge confidences to their pre-feedback values.
        Removes edges that were created from scratch (did not exist before).

        Returns {"reversed": bool, "summary": str}
        """
        item = self.get_by_id(feedback_id)
        if not item:
            return {"reversed": False, "summary": "Feedback not found."}
        if not item["applied"]:
            return {"reversed": False, "summary": "This feedback was never applied."}

        original_state = item["original_state"]
        if not original_state:
            return {"reversed": False, "summary": "No original state stored — cannot reverse."}

        outcome          = item["outcome"]
        expected_outcome = item["expected_outcome"]
        jurisdiction     = item["jurisdiction"]
        restored = []

        for key, value in original_state.items():
            if key.endswith(":new"):
                # Edge was created from scratch — remove it
                parts = key.replace(":new", "").split("→")
                if len(parts) == 2:
                    fact, eff = parts
                    if cg.graph.has_edge(fact, eff):
                        cg.graph.remove_edge(fact, eff)
                        restored.append(f"Removed created edge {fact} → {eff}")
            else:
                # Restore old confidence
                parts = key.split("→")
                if len(parts) == 2:
                    fact, eff = parts
                    key_name = "none"
                    if cg.graph.has_edge(fact, eff, key=key_name):
                        cg.graph.edges[fact, eff, key_name]["confidence"] = value
                        restored.append(
                            f"Restored {fact} → {eff} to {round(value, 3):.1%}"
                        )

        if restored:
            cg.save()

        # Mark as un-applied so it can be re-applied later
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE user_feedback SET applied = 0, original_state = '{}' WHERE id = ?",
                (feedback_id,),
            )
            conn.commit()

        summary = f"Reversed: {'; '.join(restored)}" if restored else "Nothing to restore."
        return {"reversed": True if restored else False, "summary": summary}
