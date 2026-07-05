"""CGLA-Legal web interface — chatbot UI.

Usage:
  python3 app.py
  Open http://localhost:5001
"""

import functools
import hmac
import json
import os
import secrets
import sqlite3
from datetime import datetime
from flask import Flask, Response, abort, render_template, request, jsonify, stream_with_context

from causal_graph import LegalCausalGraph
from seed import seed_legal_priors
from query import query_legal_graph, query_legal_graph_no_explain, stream_explain_outcome, OUT_OF_SCOPE_MESSAGE
from user_feedback import FeedbackStore

app = Flask(__name__)

# DATA_DIR lets Railway mount a persistent volume so user feedback + share links
# survive redeploys. Defaults to the app directory (fine for local dev; the graph
# itself re-seeds on startup if the file is absent).
_DATA_DIR = os.environ.get("DATA_DIR", os.path.dirname(__file__))
os.makedirs(_DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(_DATA_DIR, "legal_graph.db")
MODEL = os.environ.get("LLM_MODEL", "qwen2.5-coder:7b")

_cg = LegalCausalGraph(db_path=DB_PATH)
if _cg.edge_count == 0:
    _cg.seed(seed_legal_priors())

_feedback = FeedbackStore(db_path=DB_PATH)

def _init_shares(db_path: str) -> None:
    con = sqlite3.connect(db_path)
    con.execute("""
        CREATE TABLE IF NOT EXISTS shares (
            id         TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            data       TEXT NOT NULL
        )
    """)
    con.commit()
    con.close()

_init_shares(DB_PATH)

# ── Admin authentication ──────────────────────────────────────────────────────
# Admin routes mutate the causal graph and expose user-submitted feedback, so
# they must never be publicly reachable. Auth is HTTP Basic against ADMIN_PASSWORD.
# Fail closed: if ADMIN_PASSWORD is unset, admin routes 404 (feature disabled,
# existence not revealed).
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "")

# Cap request body size to blunt abuse of the LLM fallback (cost/DoS).
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024  # 64 KB
MAX_QUESTION_CHARS = 2000

# Static assets (fonts) are immutable in practice — let browsers cache hard.
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 60 * 60 * 24 * 30  # 30 days


def require_admin(view):
    """Gate a view behind HTTP Basic Auth (username ignored, password = ADMIN_PASSWORD)."""
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if not ADMIN_PASSWORD:
            abort(404)  # admin disabled — don't reveal the route exists
        auth = request.authorization
        if not auth or not hmac.compare_digest(auth.password or "", ADMIN_PASSWORD):
            return Response(
                "Authentication required.", 401,
                {"WWW-Authenticate": 'Basic realm="CGLA-Legal admin"'},
            )
        return view(*args, **kwargs)
    return wrapped


@app.route("/")
def index():
    return render_template("index.html")


# User state code → the phrase the jurisdiction guard recognises. SA is omitted:
# selecting SA means SA state law legitimately applies, so we add no marker.
_STATE_MARKER = {
    "VIC": "Victoria", "NSW": "New South Wales", "QLD": "Queensland",
    "WA": "Western Australia", "TAS": "Tasmania", "NT": "Northern Territory",
    "ACT": "Australian Capital Territory",
}


@app.route("/query", methods=["POST"])
def query():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"outcome": "outside_scope", "explanation": OUT_OF_SCOPE_MESSAGE})
    question = question[:MAX_QUESTION_CHARS]

    # Fold the user's declared state into the text so the jurisdiction guard in
    # query.py fires even when the user never names their state in the question.
    state = (data.get("state") or "").strip().upper()
    marker = _STATE_MARKER.get(state)
    guarded_question = f"(I am in {marker}.) {question}" if marker else question

    try:
        result = query_legal_graph_no_explain(guarded_question, _cg, model=MODEL)
    except Exception:
        app.logger.exception("query pipeline failed")
        return jsonify({"outcome": "outside_scope", "explanation": OUT_OF_SCOPE_MESSAGE}), 200
    if result.get("outcome") != "outside_scope":
        try:
            parts = stream_explain_outcome(question, result, model=MODEL)
        except Exception:
            # LLM narration failed — keep the deterministic graph outcome, degrade the prose.
            app.logger.exception("explanation step failed")
            parts = {}
        result["explanation_parts"] = parts
        # plain-text fallback for any callers that still read .explanation
        result["explanation"] = " ".join(parts.get(k, "") for k in ("verdict", "why", "means", "next_step")).strip() \
            or "This outcome was determined from the legal graph; a plain-English explanation is temporarily unavailable."
    else:
        result.setdefault("explanation", OUT_OF_SCOPE_MESSAGE)
    return jsonify(result)


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "edges": _cg.edge_count,
        "nodes": _cg.node_count,
        "pending_feedback": _feedback.count_pending(),
    })


@app.route("/feedback", methods=["POST"])
def feedback():
    data = request.get_json(silent=True) or {}
    question         = (data.get("question") or "").strip()
    outcome          = (data.get("outcome") or "outside_scope").strip()
    feedback_type    = (data.get("feedback_type") or "other").strip()
    expected         = (data.get("expected") or "").strip()
    expected_outcome = (data.get("expected_outcome") or "").strip()
    raw_facts        = data.get("raw_facts") or []
    jurisdiction     = (data.get("jurisdiction") or "SA").strip()

    if not question:
        return jsonify({"saved": False, "error": "question required"}), 400

    fid = _feedback.record(
        question=question,
        outcome=outcome,
        feedback_type=feedback_type,
        expected=expected,
        expected_outcome=expected_outcome,
        raw_facts=raw_facts,
        jurisdiction=jurisdiction,
    )

    return jsonify({"saved": True, "id": fid, "changes": [], "summary": "Stored for review."})


@app.route("/share", methods=["POST"])
def create_share():
    data = request.get_json(silent=True) or {}
    share_id = secrets.token_hex(5)
    con = sqlite3.connect(DB_PATH)
    con.execute(
        "INSERT INTO shares (id, created_at, data) VALUES (?, ?, ?)",
        (share_id, datetime.utcnow().isoformat(), json.dumps(data)),
    )
    con.commit()
    con.close()
    return jsonify({"share_id": share_id})


@app.route("/share/<share_id>")
def view_share(share_id: str):
    con = sqlite3.connect(DB_PATH)
    row = con.execute(
        "SELECT data FROM shares WHERE id = ?", (share_id,)
    ).fetchone()
    con.close()
    if not row:
        return "Share not found.", 404

    data = json.loads(row[0])
    parts = data.get("explanation_parts") or {}
    outcome = data.get("outcome", "")
    pos_k = {"valid","eligible","entitled","granted","compensation","immediately","periodic","remedy","refund","owed","right_exists"}
    neg_k = {"invalid","unlawful","ineligible","denied","breach","unfair","out_of_time","barred","void","offence_committed"}
    o_lower = outcome.lower()
    if any(k in o_lower for k in neg_k):
        dot_class = "negative"
    elif any(k in o_lower for k in pos_k):
        dot_class = "positive"
    else:
        dot_class = ""

    return render_template(
        "share.html",
        question=data.get("question", ""),
        outcome_label=outcome.replace("_", " "),
        dot_class=dot_class,
        path_verified=data.get("path_verified", False),
        verdict=parts.get("verdict", ""),
        why=parts.get("why", ""),
        means=parts.get("means", ""),
        next_step=parts.get("next_step", ""),
        sources=data.get("sources", []),
    )


@app.route("/admin/feedback")
@require_admin
def admin_feedback():
    items   = _feedback.get_all(limit=200)
    pending = sum(1 for i in items if not i["applied"])
    return render_template(
        "admin.html", items=items, pending=pending, total=len(items), flash=""
    )


@app.route("/admin/feedback/apply/<int:feedback_id>", methods=["POST"])
@require_admin
def admin_apply_feedback(feedback_id: int):
    result  = _feedback.apply_to_graph(feedback_id, _cg)
    summary = result.get("summary", "Applied.")
    items   = _feedback.get_all(limit=200)
    pending = sum(1 for i in items if not i["applied"])
    return render_template(
        "admin.html", items=items, pending=pending, total=len(items), flash=summary
    )


@app.route("/admin/feedback/reverse/<int:feedback_id>", methods=["POST"])
@require_admin
def admin_reverse_feedback(feedback_id: int):
    result  = _feedback.reverse_feedback(feedback_id, _cg)
    summary = result.get("summary", "Reversed.")
    items   = _feedback.get_all(limit=200)
    pending = sum(1 for i in items if not i["applied"])
    return render_template(
        "admin.html", items=items, pending=pending, total=len(items), flash=summary
    )


@app.route("/admin/feedback/export.json")
@require_admin
def export_feedback():
    """Download all feedback as a structured JSON file for offline graph expansion.

    The file is designed to be pasted into a Claude session with the instruction:
    "Here is the CGLA-Legal feedback export. Add missing edges to seed.py and
    update _keyword_facts() / FACT_EXTRACTION_PROMPT in query.py as needed."

    Each item includes:
      - diagnosis: 'missing_edge' (facts extracted but no graph path found)
                   'fact_extraction_failure' (no facts extracted at all)
                   'wrong_edge' (wrong outcome, user confirmed the correct one)
                   'manual_review' (all other types)
      - suggested_action: plain English instruction for graph expansion
    """
    items = _feedback.get_all(limit=10000)
    graph_facts = set(_cg.graph.nodes())

    export = []
    for item in items:
        raw_facts     = item["raw_facts"]
        feedback_type = item["feedback_type"]
        outcome       = item["outcome"]
        expected      = item["expected_outcome"] or item["expected"]

        # Diagnose the failure mode
        if feedback_type == "should_be_answerable":
            if not raw_facts:
                diagnosis = "fact_extraction_failure"
                suggested = (
                    f"The model extracted no facts from this question. "
                    f"Add keyword patterns to _keyword_facts() or expand "
                    f"FACT_EXTRACTION_PROMPT in query.py to recognise this scenario."
                )
            else:
                known = [f for f in raw_facts if f in graph_facts]
                unknown = [f for f in raw_facts if f not in graph_facts]
                if unknown:
                    diagnosis = "missing_fact_node"
                    suggested = (
                        f"Facts extracted ({raw_facts}) but some are not in the graph: "
                        f"{unknown}. Add these fact nodes and causal edges in seed.py."
                    )
                else:
                    diagnosis = "missing_edge"
                    suggested = (
                        f"Facts extracted ({raw_facts}) exist in the graph but no "
                        f"causal path leads to an outcome. Add edges from these facts "
                        f"to the correct outcome node in seed.py."
                    )
        elif feedback_type == "wrong_outcome":
            diagnosis = "wrong_edge"
            suggested = (
                f"Model said '{outcome}' but user expected '{expected}'. "
                f"Weaken edge(s) toward '{outcome}' and strengthen/add edge(s) "
                f"toward '{expected}' in seed.py."
            )
        elif feedback_type == "law_changed":
            diagnosis = "stale_edge"
            suggested = (
                f"The law relating to this outcome may have changed. "
                f"Review and update valid_until dates or confidence on edges "
                f"leading to '{outcome}' in seed.py."
            )
        else:
            diagnosis = "manual_review"
            suggested = "Review manually — user noted: " + (item["expected"] or "no detail given")

        export.append({
            "id":               item["id"],
            "date":             item["created_at"],
            "question":         item["question"],
            "model_outcome":    outcome,
            "expected_outcome": expected or None,
            "feedback_type":    item["type_label"],
            "jurisdiction":     item["jurisdiction"],
            "facts_extracted":  raw_facts,
            "diagnosis":        diagnosis,
            "suggested_action": suggested,
            "applied":          item["applied"],
        })

    # Sort: gaps first (most actionable), then wrong edges, then rest
    priority = {"fact_extraction_failure": 0, "missing_fact_node": 1, "missing_edge": 2,
                "wrong_edge": 3, "stale_edge": 4, "manual_review": 5}
    export.sort(key=lambda x: priority.get(x["diagnosis"], 9))

    payload = {
        "export_date": datetime.utcnow().isoformat() + "Z",
        "graph_stats": {
            "nodes": _cg.node_count,
            "edges": _cg.edge_count,
        },
        "instructions": (
            "Paste this file into a Claude Code session in the CGLA-Legal directory. "
            "Say: 'Here is the feedback export. For each item, apply the suggested_action: "
            "expand seed.py with missing edges, update _keyword_facts() in query.py for "
            "fact_extraction_failure items, and update FACT_EXTRACTION_PROMPT for "
            "unknown facts. Commit and push when done.'"
        ),
        "items": export,
    }

    return Response(
        json.dumps(payload, indent=2, ensure_ascii=False),
        mimetype="application/json",
        headers={"Content-Disposition": "attachment; filename=cgla_legal_feedback.json"},
    )


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    print(f"Graph: {_cg.edge_count} edges, {_cg.node_count} nodes")
    print(f"Pending feedback: {_feedback.count_pending()}")
    print(f"CGLA-Legal → http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
