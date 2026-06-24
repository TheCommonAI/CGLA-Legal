"""User feedback store for CGLA-Legal.

Every answer shown in the web UI has a "Flag this answer" button.
When a user submits feedback, it is stored here and optionally applied
to the causal graph:

  wrong_outcome       → weaken the edges that produced the reported outcome
  should_be_answerable→ logged as an unserviced demand (gap in the graph)
  incomplete / other  → stored for manual review; no automatic graph change
  law_changed         → stored for manual review; edges flagged

Graph changes are conservative: only wrong_outcome triggers automatic weakening.
All others require a human (via /admin/feedback) to apply them deliberately.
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
    """Persists user feedback and provides graph-learning actions."""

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
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    question      TEXT    NOT NULL,
                    outcome       TEXT    NOT NULL,
                    feedback_type TEXT    NOT NULL,
                    expected      TEXT    DEFAULT '',
                    raw_facts     TEXT    DEFAULT '[]',
                    jurisdiction  TEXT    DEFAULT 'SA',
                    applied       INTEGER DEFAULT 0,
                    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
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
        raw_facts: Optional[List[str]] = None,
        jurisdiction: str = "SA",
    ) -> int:
        """Persist one feedback item and return its row id."""
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO user_feedback
                    (question, outcome, feedback_type, expected, raw_facts, jurisdiction)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    question,
                    outcome,
                    feedback_type,
                    expected or "",
                    json.dumps(raw_facts or []),
                    jurisdiction,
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
                       raw_facts, jurisdiction, applied, created_at
                FROM user_feedback
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = cur.fetchall()
        return [
            {
                "id":            r[0],
                "question":      r[1],
                "outcome":       r[2],
                "feedback_type": r[3],
                "expected":      r[4],
                "raw_facts":     json.loads(r[5] or "[]"),
                "jurisdiction":  r[6],
                "applied":       bool(r[7]),
                "created_at":    r[8],
                "type_label":    FEEDBACK_TYPES.get(r[3], r[3]),
            }
            for r in rows
        ]

    def get_pending(self) -> List[Dict[str, Any]]:
        all_items = self.get_all()
        return [i for i in all_items if not i["applied"]]

    def count_pending(self) -> int:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "SELECT COUNT(*) FROM user_feedback WHERE applied = 0"
            )
            return cur.fetchone()[0]

    # ------------------------------------------------------------------
    # Apply feedback to graph
    # ------------------------------------------------------------------

    def apply_to_graph(self, feedback_id: int, cg) -> Dict[str, Any]:
        """Apply a single feedback item to the causal graph.

        wrong_outcome → weaken edges that caused the reported outcome
        All others    → mark applied (no auto graph edit)

        Returns {"applied": bool, "action": str}
        """
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                """
                SELECT outcome, feedback_type, raw_facts, jurisdiction, applied
                FROM user_feedback WHERE id = ?
                """,
                (feedback_id,),
            )
            row = cur.fetchone()

        if not row:
            return {"applied": False, "action": "not_found"}

        outcome, feedback_type, raw_facts_json, jurisdiction, already_applied = row
        if already_applied:
            return {"applied": False, "action": "already_applied"}

        raw_facts: List[str] = json.loads(raw_facts_json or "[]")
        action = "marked_reviewed"

        if feedback_type == "wrong_outcome" and raw_facts:
            weakened = 0
            for fact in raw_facts:
                edges = cg.get_edges_for_fact(fact, jurisdiction=jurisdiction)
                for edge in edges:
                    if edge["effect"] == outcome:
                        cg.weaken_edge(fact, outcome, None)
                        weakened += 1
            if weakened:
                cg.save()
                action = f"weakened_{weakened}_edges"

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE user_feedback SET applied = 1 WHERE id = ?",
                (feedback_id,),
            )
            conn.commit()

        return {"applied": True, "action": action}
