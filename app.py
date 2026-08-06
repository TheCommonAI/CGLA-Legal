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
import time
from datetime import datetime, timedelta
from typing import Optional
from flask import Flask, Response, abort, current_app, jsonify, redirect, render_template, request, stream_with_context
from werkzeug.middleware.proxy_fix import ProxyFix

from causal_graph import LegalCausalGraph
from seed import seed_legal_priors
from query import (
    query_legal_graph, query_legal_graph_no_explain, stream_explain_outcome, OUT_OF_SCOPE_MESSAGE,
    propose_facts, finalize_confirmed_facts, merge_correction_into_facts, facts_to_plain_english,
)
from user_feedback import FeedbackStore
from classifier import _DOMAIN_TO_CONDITIONS

# condition tag -> domain label, for grouping the admin graph view. A condition
# can appear under more than one domain in classifier.py; first match wins.
_CONDITION_TO_DOMAIN = {}
for _domain, _conditions in _DOMAIN_TO_CONDITIONS.items():
    for _cond in _conditions:
        _CONDITION_TO_DOMAIN.setdefault(_cond, _domain)

app = Flask(__name__)

# DATA_DIR lets Railway mount a persistent volume so user feedback + share links
# survive redeploys. Defaults to the app directory (fine for local dev; the graph
# itself re-seeds on startup if the file is absent).
_DATA_DIR = os.environ.get("DATA_DIR", os.path.dirname(__file__))
os.makedirs(_DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(_DATA_DIR, "legal_graph.db")
MODEL = os.environ.get("LLM_MODEL", "qwen2.5-coder:7b")

def _seed_fingerprint() -> str:
    """Content hash of seed.py's edge list. Stored in the DB at seed time so a
    changed seed triggers a reseed on the next boot."""
    import hashlib
    payload = json.dumps(seed_legal_priors(), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _stored_fingerprint(db_path: str) -> str:
    try:
        con = sqlite3.connect(db_path)
        row = con.execute(
            "SELECT data FROM graph_store WHERE name = 'seed_fingerprint'"
        ).fetchone()
        con.close()
        return row[0] if row else ""
    except sqlite3.Error:
        return ""


def _store_fingerprint(db_path: str, fp: str) -> None:
    con = sqlite3.connect(db_path)
    con.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_graph_store_name ON graph_store(name)"
    )
    con.execute(
        "INSERT OR REPLACE INTO graph_store (name, data) VALUES (?, ?)",
        ("seed_fingerprint", fp),
    )
    con.commit()
    con.close()


_cg = LegalCausalGraph(db_path=DB_PATH)
# Reseed when the DB is empty OR seed.py has changed since the DB was seeded.
# The edge_count==0 check alone is a trap once DATA_DIR sits on a persistent
# volume: the graph would freeze at whatever seed.py said on the day the volume
# was attached, and every later law correction would silently never deploy.
# Reseeding rebuilds the graph tables only — feedback, shares and pending
# confirmations live in separate tables and are untouched. (Confidence
# adjustments applied by past feedback are intentionally reset: a new seed is
# a new statement of the law.)
_current_fp = _seed_fingerprint()
if _cg.edge_count == 0 or _stored_fingerprint(DB_PATH) != _current_fp:
    if _cg.edge_count:
        app.logger.warning("seed.py changed since DB was seeded — reseeding graph")
        _cg.graph.clear()
        _cg._conjunction_gates = []
    _cg.seed(seed_legal_priors())
    _cg.save()
    _store_fingerprint(DB_PATH, _current_fp)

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

def _init_pending_confirmations(db_path: str) -> None:
    con = sqlite3.connect(db_path)
    con.execute("""
        CREATE TABLE IF NOT EXISTS pending_confirmations (
            id               TEXT PRIMARY KEY,
            created_at       TEXT NOT NULL,
            question         TEXT NOT NULL,
            state            TEXT NOT NULL DEFAULT '',
            jurisdiction     TEXT NOT NULL,
            as_of            TEXT NOT NULL,
            facts            TEXT NOT NULL,
            numeric_context  TEXT NOT NULL DEFAULT '{}',
            source           TEXT NOT NULL DEFAULT '',
            round            INTEGER NOT NULL DEFAULT 1
        )
    """)
    con.commit()
    con.close()

_init_pending_confirmations(DB_PATH)

# Confirm-before-answer loop: propose extracted facts, let the user confirm or
# correct them, before ever touching the causal graph's final outcome. State is
# DB-backed (not in-memory) because the app runs multi-worker gunicorn — a round
# trip can land on a different worker than the one that proposed the facts.
MAX_CONFIRM_ROUNDS = 4
CONFIRM_TTL_HOURS = 2

# ── Admin authentication ──────────────────────────────────────────────────────
# Admin routes mutate the causal graph and expose user-submitted feedback, so
# they must never be publicly reachable. Auth is HTTP Basic against ADMIN_PASSWORD.
# Fail closed: if ADMIN_PASSWORD is unset, admin routes 404 (feature disabled,
# existence not revealed).
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "")

# ── Public API authentication ─────────────────────────────────────────────────
# /api/query is a single-shot machine-readable endpoint (no confirm loop). If
# API_KEY is set, callers must send it via X-Api-Key — mirrors ADMIN_PASSWORD's
# pattern but open (not fail-closed) when unset, since this isn't sensitive data,
# just a cost lever: set API_KEY in production to require a key.
API_KEY = os.environ.get("API_KEY", "")

# Cap request body size to blunt abuse of the LLM fallback (cost/DoS).
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024  # 64 KB
MAX_QUESTION_CHARS = 2000

# Static assets (fonts) are immutable in practice — let browsers cache hard.
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 60 * 60 * 24 * 30  # 30 days

# ── Reverse-proxy handling ────────────────────────────────────────────────────
# Railway (and most PaaS hosts) put the app behind a reverse proxy. Enable
# ProxyFix only when we know that's the case so X-Forwarded-For is trusted and
# rate-limit buckets are keyed by the real client IP, not the proxy's.
_TRUSTED_PROXY = os.environ.get("TRUSTED_PROXY", "").lower() in ("1", "true", "yes")
if _TRUSTED_PROXY:
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

# ── Simple in-memory rate limiting ───────────────────────────────────────────
# Token-bucket per IP per route key. Limits are per gunicorn worker; that is
# enough to stop casual bots and script floods without adding Redis. Upgrade to
# Flask-Limiter + Redis if we ever scale beyond a single instance.
_RATE_LIMITS = {
    "query":   (10, 60),
    "confirm": (10, 60),
    "feedback": (10, 60),
    "share":    (20, 60),
    "admin":    (30, 60),
    "api":      (20, 60),
    "default":  (120, 60),
}
_RATE_BUCKETS: dict = {}  # key -> (last_update, tokens)


def _client_ip() -> str:
    """Return the best-guess client IP; ProxyFix must be enabled on Railway."""
    return request.access_route[0] if request.access_route else (request.remote_addr or "unknown")


def _prune_pending_confirmations() -> None:
    """Drop pending-confirmation rows older than CONFIRM_TTL_HOURS — an
    abandoned confirm loop shouldn't linger forever. Called opportunistically
    rather than on a background timer, matching this app's no-cron-job design."""
    cutoff = (datetime.utcnow() - timedelta(hours=CONFIRM_TTL_HOURS)).isoformat()
    con = sqlite3.connect(DB_PATH)
    con.execute("DELETE FROM pending_confirmations WHERE created_at < ?", (cutoff,))
    con.commit()
    con.close()


def _prune_rate_buckets(now: float) -> None:
    """Drop bucket entries older than one hour to avoid unbounded memory growth."""
    cutoff = now - 3600
    stale = [k for k, (last, _) in _RATE_BUCKETS.items() if last < cutoff]
    for k in stale:
        del _RATE_BUCKETS[k]


def _check_rate_limit(key: str, max_tokens: int, window: float) -> Optional[Response]:
    """Return a 429 Response if the bucket is empty, otherwise consume one token."""
    if current_app.config.get("TESTING"):
        return None
    now = time.time()
    bucket_key = f"{_client_ip()}:{key}"
    last, tokens = _RATE_BUCKETS.get(bucket_key, (now, float(max_tokens)))
    tokens = min(float(max_tokens), tokens + (now - last) * (max_tokens / window))
    if tokens < 1.0:
        retry_after = int((1.0 - tokens) * window / max_tokens) + 1
        return Response(
            json.dumps({"error": "Rate limit exceeded. Please slow down."}),
            status=429,
            mimetype="application/json",
            headers={"Retry-After": str(retry_after)},
        )
    _RATE_BUCKETS[bucket_key] = (now, tokens - 1.0)
    if len(_RATE_BUCKETS) > 10000:
        _prune_rate_buckets(now)
    return None


def rate_limit(max_tokens: int, window: float):
    """Decorator applying a token-bucket limit to a route."""
    def decorator(view):
        @functools.wraps(view)
        def wrapped(*args, **kwargs):
            blocked = _check_rate_limit(view.__name__, max_tokens, window)
            if blocked is not None:
                return blocked
            return view(*args, **kwargs)
        return wrapped
    return decorator


@app.before_request
def _global_rate_limit() -> Optional[Response]:
    """Default per-IP cap across the whole site, excluding static assets."""
    if request.endpoint == "static" or request.path.startswith("/static/"):
        return None
    return _check_rate_limit("default", *_RATE_LIMITS["default"])


@app.after_request
def _robots_headers(response):
    """Tell search engines not to index admin, share, or feedback URLs."""
    if request.path.startswith(("/admin", "/share", "/feedback")):
        response.headers.setdefault("X-Robots-Tag", "noindex")
    return response


def require_admin(view):
    """Gate a view behind HTTP Basic Auth (username ignored, password = ADMIN_PASSWORD)."""
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if not ADMIN_PASSWORD:
            abort(404)  # admin disabled — don't reveal the route exists
        # Admin is enabled, so apply a stricter rate limit before checking auth
        # to slow down credential-stuffing / brute-force attempts on /admin.
        blocked = _check_rate_limit("admin", *_RATE_LIMITS["admin"])
        if blocked is not None:
            return blocked
        auth = request.authorization
        if not auth or not hmac.compare_digest(auth.password or "", ADMIN_PASSWORD):
            return Response(
                "Authentication required.", 401,
                {"WWW-Authenticate": 'Basic realm="CGLA-Legal admin"'},
            )
        return view(*args, **kwargs)
    return wrapped


def require_api_key(view):
    """If API_KEY is configured, require a matching X-Api-Key header."""
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if API_KEY and not hmac.compare_digest(request.headers.get("X-Api-Key", ""), API_KEY):
            return jsonify({"error": "Invalid or missing X-Api-Key header."}), 401
        return view(*args, **kwargs)
    return wrapped


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/robots.txt")
def robots_txt():
    return Response(
        "User-agent: *\n"
        "Disallow: /query\n"
        "Disallow: /query/confirm\n"
        "Disallow: /api\n"
        "Disallow: /feedback\n"
        "Disallow: /share\n"
        "Disallow: /admin\n"
        "Allow: /\n",
        mimetype="text/plain",
    )


# User state code → the phrase the jurisdiction guard recognises. SA is omitted:
# selecting SA means SA state law legitimately applies, so we add no marker.
_STATE_MARKER = {
    "VIC": "Victoria", "NSW": "New South Wales", "QLD": "Queensland",
    "WA": "Western Australia", "TAS": "Tasmania", "NT": "Northern Territory",
    "ACT": "Australian Capital Territory",
}


def _build_explanation(question: str, result: dict) -> dict:
    """Attach the plain-English explanation to a finalized graph result.
    Lifted verbatim from the pre-confirm-loop /query route so both the
    no-confirmation-needed path and /query/confirm produce identical shapes."""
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
    return result


@app.route("/query", methods=["POST"])
@rate_limit(10, 60)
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
        proposal = propose_facts(guarded_question, _cg, model=MODEL)
    except Exception:
        app.logger.exception("query pipeline failed")
        return jsonify({"outcome": "outside_scope", "explanation": OUT_OF_SCOPE_MESSAGE}), 200

    if not proposal.get("needs_confirmation"):
        proposal.pop("needs_confirmation", None)
        proposal.setdefault("explanation", OUT_OF_SCOPE_MESSAGE)
        return jsonify(proposal)

    _prune_pending_confirmations()
    token = secrets.token_hex(5)
    con = sqlite3.connect(DB_PATH)
    con.execute(
        "INSERT INTO pending_confirmations "
        "(id, created_at, question, state, jurisdiction, as_of, facts, numeric_context, source, round) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            token, datetime.utcnow().isoformat(), question, state,
            proposal["jurisdiction"], proposal["as_of"], json.dumps(proposal["facts"]),
            json.dumps(proposal.get("numeric_context") or {}), proposal.get("source", ""), 1,
        ),
    )
    con.commit()
    con.close()

    return jsonify({
        "status": "pending_confirmation",
        "confirm_token": token,
        "round": 1,
        "max_rounds": MAX_CONFIRM_ROUNDS,
        "restated_facts": proposal["restated_facts"],
        "raw_facts": proposal["facts"],
        "jurisdiction": proposal["jurisdiction"],
    })


@app.route("/query/confirm", methods=["POST"])
@rate_limit(10, 60)
def query_confirm():
    data = request.get_json(silent=True) or {}
    token = (data.get("confirm_token") or "").strip()
    action = (data.get("action") or "").strip()
    correction_text = (data.get("correction_text") or "").strip()[:MAX_QUESTION_CHARS]
    client_facts = data.get("facts")

    _prune_pending_confirmations()
    con = sqlite3.connect(DB_PATH)
    row = con.execute(
        "SELECT question, state, jurisdiction, as_of, facts, numeric_context, source, round "
        "FROM pending_confirmations WHERE id = ?",
        (token,),
    ).fetchone()

    if not row:
        con.close()
        return jsonify({
            "status": "expired",
            "outcome": "outside_scope",
            "explanation": "This confirmation has expired or was already answered — please ask your question again.",
        })

    question, state, jurisdiction, as_of, facts_json, nc_json, source, round_num = row
    facts = json.loads(facts_json)
    numeric_context = json.loads(nc_json)

    def _finalize_and_close(final_facts, answered_with_available_facts=False):
        con.execute("DELETE FROM pending_confirmations WHERE id = ?", (token,))
        con.commit()
        con.close()
        try:
            result = finalize_confirmed_facts(
                question, _cg, final_facts, jurisdiction,
                numeric_context=numeric_context, model=MODEL, as_of=as_of,
            )
        except Exception:
            app.logger.exception("finalize_confirmed_facts failed")
            return jsonify({"outcome": "outside_scope", "explanation": OUT_OF_SCOPE_MESSAGE}), 200
        if answered_with_available_facts:
            result["answered_with_available_facts"] = True
        return jsonify(_build_explanation(question, result))

    if action == "correct" and correction_text and round_num < MAX_CONFIRM_ROUNDS:
        try:
            merged = merge_correction_into_facts(
                question, facts, correction_text, _cg, jurisdiction, model=MODEL,
            )
        except Exception:
            app.logger.exception("merge_correction_into_facts failed")
            merged = {"facts": facts, "merge_failed": True}

        new_facts = merged.get("facts") or []
        if not new_facts:
            con.execute("DELETE FROM pending_confirmations WHERE id = ?", (token,))
            con.commit()
            con.close()
            return jsonify({"status": "expired", "outcome": "outside_scope", "explanation": OUT_OF_SCOPE_MESSAGE})

        # Tell the user explicitly when their correction didn't change anything —
        # either the merge failed outright, or the model re-selected the same
        # facts. Without this, re-showing an identical fact list looks like the
        # correction button silently did nothing.
        correction_had_no_effect = bool(merged.get("merge_failed")) or set(new_facts) == set(facts)

        new_round = round_num + 1
        con.execute(
            "UPDATE pending_confirmations SET facts = ?, round = ? WHERE id = ?",
            (json.dumps(new_facts), new_round, token),
        )
        con.commit()
        con.close()

        return jsonify({
            "status": "pending_confirmation",
            "confirm_token": token,
            "round": new_round,
            "max_rounds": MAX_CONFIRM_ROUNDS,
            "restated_facts": facts_to_plain_english(new_facts),
            "raw_facts": new_facts,
            "jurisdiction": jurisdiction,
            "correction_had_no_effect": correction_had_no_effect,
        })

    # action == "confirm", or the round cap was hit, or an empty correction was sent.
    # If the client sent a selected subset of facts (checklist UI), validate and use it.
    final_facts = facts
    if action == "confirm" and isinstance(client_facts, list):
        stored_set = set(facts)
        validated = [f for f in client_facts if f in stored_set]
        dropped = len(client_facts) - len(validated)
        if dropped:
            app.logger.warning(
                "confirm facts dropped %d item(s) not in stored facts for token %s",
                dropped, token,
            )
        final_facts = validated
    return _finalize_and_close(final_facts, answered_with_available_facts=(round_num >= MAX_CONFIRM_ROUNDS and action == "correct"))


@app.route("/api/query", methods=["POST"])
@rate_limit(*_RATE_LIMITS["api"])
@require_api_key
def api_query():
    """Single-shot machine-readable query: one call in, one answer out.

    No confirm-before-answer loop — this trades the accuracy gains of that
    loop (see /query) for a plain request/response cycle suited to scripts
    and other services. Optionally gated by API_KEY (X-Api-Key header).
    """
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "question is required"}), 400
    question = question[:MAX_QUESTION_CHARS]

    state = (data.get("state") or "").strip().upper()
    marker = _STATE_MARKER.get(state)
    guarded_question = f"(I am in {marker}.) {question}" if marker else question

    try:
        result = query_legal_graph_no_explain(guarded_question, _cg, model=MODEL)
    except Exception:
        app.logger.exception("api_query pipeline failed")
        return jsonify({"outcome": "outside_scope", "explanation": OUT_OF_SCOPE_MESSAGE}), 200

    return jsonify(_build_explanation(question, result))


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "edges": _cg.edge_count,
        "nodes": _cg.node_count,
        "pending_feedback": _feedback.count_pending(),
    })


@app.route("/feedback", methods=["POST"])
@rate_limit(10, 60)
def feedback():
    data = request.get_json(silent=True) or {}
    question         = (data.get("question") or "").strip()
    outcome          = (data.get("outcome") or "outside_scope").strip()
    feedback_type    = (data.get("feedback_type") or "other").strip()
    expected         = (data.get("expected") or "").strip()
    expected_outcome = (data.get("expected_outcome") or "").strip()
    raw_facts        = data.get("raw_facts") or []
    jurisdiction     = (data.get("jurisdiction") or "SA").strip()
    causal_path      = data.get("causal_path") or []
    as_of            = (data.get("as_of") or "").strip()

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
        causal_path=causal_path if isinstance(causal_path, list) else [],
        as_of=as_of,
        # Railway injects the deployed commit sha; ties every flag to the exact
        # code + graph that produced the answer (the LLM path is
        # non-deterministic, so re-running is not guaranteed to reproduce it).
        app_version=os.environ.get("RAILWAY_GIT_COMMIT_SHA", "")[:10] or "dev",
    )

    return jsonify({"saved": True, "id": fid, "changes": [], "summary": "Stored for review."})


@app.route("/share", methods=["POST"])
@rate_limit(20, 60)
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


@app.route("/admin/feedback/delete/<int:feedback_id>", methods=["POST"])
@require_admin
def admin_delete_feedback(feedback_id: int):
    result  = _feedback.delete_feedback(feedback_id, _cg)
    summary = result.get("summary", "Deleted.")
    items   = _feedback.get_all(limit=200)
    pending = sum(1 for i in items if not i["applied"])
    return render_template(
        "admin.html", items=items, pending=pending, total=len(items), flash=summary
    )


@app.route("/admin/feedback/clear", methods=["POST"])
@require_admin
def admin_clear_feedback():
    result  = _feedback.clear_all(_cg)
    deleted = result.get("deleted", 0)
    reversed_first = result.get("reversed_first", 0)
    if deleted == 0:
        summary = "No feedback to clear."
    else:
        summary = f"Cleared {deleted} feedback entries"
        if reversed_first:
            summary += f" (reversed {reversed_first} applied first)"
        summary += "."
    items   = _feedback.get_all(limit=200)
    pending = sum(1 for i in items if not i["applied"])
    return render_template(
        "admin.html", items=items, pending=pending, total=len(items), flash=summary
    )


@app.route("/admin/graph")
@require_admin
def admin_graph():
    """Interactive visualization + verification console for the causal graph.

    Read-only graph view is the default; the 'Test a question' panel runs the
    real production pipeline (query_legal_graph_no_explain) so what you see
    highlighted is exactly what a live user query would traverse, not a
    simulated version of it.
    """
    return render_template("admin_graph.html")


@app.route("/admin/graph/data.json")
@require_admin
def admin_graph_data():
    edges = _cg.get_all_edges()
    nodes = {}
    out_edges = []
    trust_counts = {"verified": 0, "prior_knowledge": 0, "trial_verified": 0, "flagged": 0}
    domains_seen = set()
    for e in edges:
        cause, effect = e["cause"], e["effect"]
        domain = _CONDITION_TO_DOMAIN.get(e.get("condition"), "other")
        domains_seen.add(domain)
        for n in (cause, effect):
            if n not in nodes:
                nodes[n] = {
                    "id": n,
                    "label": n.replace("_", " "),
                    "terminal": _cg._is_terminal_outcome(n),
                    "domain": domain,
                }
        provenance = e.get("provenance")
        verified = e.get("verified", False)
        if provenance == "statute_parsed":
            trust = "verified"
        elif verified is False:
            trust = "flagged"
        elif provenance == "trial_verified":
            trust = "trial_verified"
        else:
            trust = "prior_knowledge"
        trust_counts[trust] += 1
        out_edges.append({
            "from": cause,
            "to": effect,
            "condition": e.get("condition"),
            "domain": domain,
            "confidence": e.get("confidence"),
            "jurisdiction": e.get("jurisdiction"),
            "valid_from": e.get("valid_from"),
            "valid_until": e.get("valid_until"),
            "source": e.get("statute"),
            "provenance": provenance,
            "verified": verified,
            "trust": trust,
        })
    gates = []
    for g in _cg._conjunction_gates:
        gates.append({
            "requires_all": g.get("requires_all", []),
            "effect": g.get("effect"),
            "confidence": g.get("confidence"),
            "jurisdiction": g.get("jurisdiction"),
            "source": g.get("source"),
            "provenance": g.get("provenance"),
        })
    return jsonify({
        "nodes": list(nodes.values()),
        "edges": out_edges,
        "gates": gates,
        "edge_count": _cg.edge_count,
        "node_count": _cg.node_count,
        "trust_counts": trust_counts,
        "domains": sorted(domains_seen),
    })


@app.route("/admin/graph/traverse", methods=["POST"])
@require_admin
def admin_graph_traverse():
    """Run a plain-English question through the real query pipeline and return
    the resolved facts + causal path, for highlighting on the graph view."""
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "question is required"}), 400
    result = query_legal_graph_no_explain(question, _cg, model=MODEL)
    return jsonify({
        "outcome": result.get("outcome"),
        "outcomes": result.get("outcomes", [result.get("outcome")] if result.get("outcome") else []),
        "raw_facts": result.get("raw_facts", []),
        "causal_path": result.get("causal_path", []),
        "confidence": result.get("confidence"),
    })


@app.route("/admin/graph/verify", methods=["POST"])
@require_admin
def admin_graph_verify():
    """Promote an edge to verified with an attached statute citation — the
    'crowd cross-check' review action: a team member reads the actual
    legislation and confirms (or corrects) the citation before it's trusted."""
    cause = (request.form.get("cause") or "").strip()
    effect = (request.form.get("effect") or "").strip()
    condition = (request.form.get("condition") or "").strip() or None
    citation = (request.form.get("citation") or "").strip()
    if not (cause and effect and citation):
        return redirect("/admin/graph")
    _cg.mark_verified(cause, effect, condition, citation)
    return redirect("/admin/graph")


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
            "comment":          item["expected"] or None,
            "feedback_type":    item["type_label"],
            "jurisdiction":     item["jurisdiction"],
            "facts_extracted":  raw_facts,
            "causal_path":      item.get("causal_path") or [],
            "as_of":            item.get("as_of") or None,
            "app_version":      item.get("app_version") or None,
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


# Held-out generalisation figures. NOT computed live: they come from
# run_paraphrase_benchmark.py on the production retrieval path, and benchmark_history
# .jsonl is excluded from the production image. Update these when that suite is re-run.
BENCHMARK = {
    "held_out_total": 53,
    "in_scope_total": 46,
    "in_scope_correct": 38,
    "out_of_scope_total": 7,
    "out_of_scope_correct": 7,
    "held_out_correct": 45,  # = in_scope_correct + out_of_scope_correct
    # Same 53 questions, no graph, neutral judge. Overall this system wins
    # (45/53 vs 40/53) because it refuses the 7 out-of-scope questions while
    # Sonnet answers all 7 wrongly. Sonnet is slightly ahead on in-scope recall
    # (40/46 vs 38/46). Both facts are stated plainly on the page.
    "rival_name": "Claude Sonnet",
    "sonnet_correct": 40,
    "rival_in_scope": 40,
    "rival_out_of_scope": 0,
    # The product argument is NOT "small model punches above its weight".
    # The 8B model is not doing the legal reasoning; it handles language in and
    # language out. The graph does the reasoning. That's a categorical difference,
    # not a scaling one — and harder for a skeptic to dismiss than a size claim.
    "our_params": "8B",
    "as_at": "2026-08-06",
}

# At/below this many edges an area is a stub: it answers the obvious question and
# little else. Surfaced deliberately — a coverage page that hides its thin areas is
# marketing, not data.
THIN_AREA_MAX_EDGES = 4


@app.route("/data")
def data_page():
    """Coverage computed from the live graph, so the page cannot go stale."""
    import re as _re
    from collections import Counter

    edges = _cg.get_all_edges()
    acts: Counter = Counter()
    for e in edges:
        statute = e.get("statute") or ""
        m = _re.match(r"([A-Z][^,;—\-]*?\d{4}[^\s]*\s*\([A-Za-z]+\))", statute)
        acts[m.group(1) if m else "Australian Consumer Law and other"] += 1

    ranked = acts.most_common()
    deep = [(a, n) for a, n in ranked if n > THIN_AREA_MAX_EDGES]
    thin = [(a, n) for a, n in ranked if n <= THIN_AREA_MAX_EDGES]

    return render_template(
        "data.html",
        edges=len(edges),
        nodes=_cg.node_count,
        acts=len(acts),
        deep=deep,
        thin=thin,
        max_depth=ranked[0][1] if ranked else 1,
        b=BENCHMARK,
    )


@app.route("/status")
def status_redirect():
    """Redirect to the public uptime/status page."""
    return redirect("https://common-cgla-uptime.up.railway.app/status/uptime", code=302)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    print(f"Graph: {_cg.edge_count} edges, {_cg.node_count} nodes")
    print(f"Pending feedback: {_feedback.count_pending()}")
    print(f"CGLA-Legal → http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
