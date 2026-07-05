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
from flask import Flask, Response, abort, render_template_string, request, jsonify, stream_with_context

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

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <meta name="description" content="Free legal information for South Australian and federal law — tenancy, employment, consumer rights, unfair dismissal, family violence, and more. Answers cite the statute they came from.">
  <title>CGLA-Legal. — Statute-grounded legal reasoning.</title>
  <link rel="preload" href="/static/fonts/WildPinesPark-Regular.woff2" as="font" type="font/woff2" crossorigin>
  <link rel="preload" href="/static/fonts/NotemakersMark-Regular.woff2" as="font" type="font/woff2" crossorigin>
  <style>
    @font-face {
      font-family: 'Wild Pines Park';
      src: url('/static/fonts/WildPinesPark-Regular.woff2') format('woff2'),
           url('/static/fonts/WildPinesPark-Regular.woff') format('woff');
      font-weight: 400;
      font-style: normal;
      font-display: swap;
    }

    @font-face {
      font-family: 'Notemakers Mark';
      src: url('/static/fonts/NotemakersMark-Regular.woff2') format('woff2'),
           url('/static/fonts/NotemakersMark-Regular.woff') format('woff');
      font-weight: 400;
      font-style: normal;
      font-display: swap;
    }

    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    :root {
      --ink-charcoal:      #282624;
      --ink-charcoal-deep: #1F1D1B;
      --paper-warm:        #EDE9E1;
      --paper-warm-72:     rgba(237,233,225,0.72);
      --paper-warm-40:     #9a9693;
      --paper-bright:      #FAF7F1;
      --accent-blue:       #92B4C8;
      --grain-opacity:     0.06;
      --font-display: 'Wild Pines Park', 'Georgia', serif;
      --font-body:    'Notemakers Mark', Georgia, serif;
      --font-mono:    'SF Mono', 'Fira Code', monospace;
      --nav-h: 4.5rem;
    }

    html { font-size: 17px; -webkit-font-smoothing: antialiased; }

    body {
      font-family: var(--font-body);
      background: var(--ink-charcoal);
      color: var(--paper-warm);
      display: flex;
      flex-direction: column;
      height: 100vh;
      overflow: hidden;
    }

    /* ── Grain overlay ── */
    .grain {
      position: fixed;
      inset: 0;
      pointer-events: none;
      z-index: 9998;
      opacity: var(--grain-opacity);
      background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='256' height='256'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.75' numOctaves='4' stitchTiles='stitch'/%3E%3CfeColorMatrix type='saturate' values='0'/%3E%3C/filter%3E%3Crect width='256' height='256' filter='url(%23n)'/%3E%3C/svg%3E");
      background-repeat: repeat;
      background-size: 256px 256px;
    }

    /* ── Nav ── */
    .site-nav {
      flex-shrink: 0;
      position: relative;
      z-index: 100;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 clamp(1.5rem, 5vw, 3.5rem);
      height: var(--nav-h);
      border-bottom: 1px solid rgba(237,233,225,0.08);
      background: transparent;
    }

    .nav-wordmark {
      font-family: var(--font-display);
      font-size: clamp(1.15rem, 2vw, 1.4rem);
      letter-spacing: -0.025em;
      color: var(--paper-warm);
      text-decoration: none;
      font-weight: 400;
      line-height: 1;
    }

    .nav-beta {
      font-family: var(--font-display);
      font-size: 0.75em;
      letter-spacing: 0;
      color: var(--paper-warm-40);
      font-weight: 400;
    }
    .nav-caption {
      font-family: var(--font-body);
      font-size: 0.78rem;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--paper-warm-40);
    }

    .nav-about-link {
      font-family: var(--font-body);
      font-size: 0.78rem;
      letter-spacing: 0.04em;
      color: var(--paper-warm-40);
      text-decoration: none;
      margin-left: auto;
      padding: 0.25rem 0.5rem;
      border: 1px solid rgba(237,233,225,0.18);
      border-radius: 2px;
      transition: color 0.15s, border-color 0.15s;
    }
    .nav-about-link:hover {
      color: var(--paper-warm);
      border-color: rgba(237,233,225,0.4);
    }

    /* ── Chat area ── */
    .chat-wrap {
      flex: 1;
      overflow-y: auto;
      padding: 2.5rem 0 1rem;
      scroll-behavior: smooth;
    }

    .chat-wrap::-webkit-scrollbar { width: 4px; }
    .chat-wrap::-webkit-scrollbar-track { background: transparent; }
    .chat-wrap::-webkit-scrollbar-thumb { background: rgba(237,233,225,0.12); border-radius: 4px; }

    .chat-inner {
      max-width: 680px;
      margin: 0 auto;
      padding: 0 clamp(1.2rem, 5vw, 2.5rem) 3rem;
      display: flex;
      flex-direction: column;
      gap: 2.5rem;
    }

    /* ── Welcome state ── */
    .welcome {
      display: flex;
      flex-direction: column;
      align-items: flex-start;
      min-height: 55vh;
      justify-content: center;
      gap: 2rem;
    }

    .welcome-heading {
      font-family: var(--font-display);
      font-size: clamp(2.4rem, 6vw, 4rem);
      line-height: 1.15;
      letter-spacing: -0.02em;
      color: var(--paper-warm);
      max-width: 18ch;
    }

    .welcome-sub {
      font-family: var(--font-body);
      font-size: 1.05rem;
      color: var(--paper-warm-72);
      line-height: 1.72;
      max-width: 46ch;
    }

    .examples-label {
      font-family: var(--font-body);
      font-size: 0.72rem;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--paper-warm-40);
      margin-bottom: 0.75rem;
    }

    .examples-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      width: 100%;
    }

    /* Paper card base */
    .paper-card {
      background: var(--paper-bright);
      color: var(--ink-charcoal-deep);
      position: relative;
      box-shadow: 3px 5px 14px rgba(0,0,0,0.32), 0 1px 3px rgba(0,0,0,0.16);
      transition: transform 220ms ease-out, box-shadow 220ms ease-out;
      overflow: hidden;
    }

    .paper-card::before {
      content: '';
      position: absolute;
      inset: 0;
      pointer-events: none;
      background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='64' height='64'%3E%3Cfilter id='p'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3CfeColorMatrix type='saturate' values='0'/%3E%3CfeComponentTransfer%3E%3CfeFuncA type='linear' slope='0.03'/%3E%3C/feComponentTransfer%3E%3C/filter%3E%3Crect width='64' height='64' filter='url(%23p)'/%3E%3C/svg%3E");
      background-repeat: repeat;
      background-size: 64px 64px;
      opacity: 0.55;
    }

    .example-card {
      padding: 0.85rem 1.1rem;
      font-family: var(--font-body);
      font-size: 0.85rem;
      line-height: 1.45;
      cursor: pointer;
      border: none;
      text-align: left;
    }

    .example-card:nth-child(odd)  { transform: rotate(-0.7deg); }
    .example-card:nth-child(even) { transform: rotate(0.5deg); }
    .example-card:nth-child(3n)   { transform: rotate(-0.3deg); }

    .example-card:hover {
      transform: translateY(-2px) rotate(0deg) !important;
      box-shadow: 5px 10px 24px rgba(0,0,0,0.35), 0 2px 6px rgba(0,0,0,0.18);
    }

    /* ── Message fade-in ── */
    @keyframes msg-in {
      from { opacity: 0; transform: translateY(10px); }
      to   { opacity: 1; transform: translateY(0); }
    }

    /* ── Messages ── */
    .msg {
      display: flex;
      flex-direction: column;
      gap: 0.5rem;
      animation: msg-in 0.3s cubic-bezier(0.22,1,0.36,1) both;
    }

    .msg-user {
      align-self: flex-end;
      max-width: 75%;
    }

    .msg-user .bubble {
      padding: 0.85rem 1.2rem;
      font-family: var(--font-body);
      font-size: 0.95rem;
      line-height: 1.6;
      transform: rotate(0.4deg);
    }

    .msg-system { max-width: 100%; }

    /* ── System response card ── */
    .response-wrap {
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
    }

    .response-sender {
      font-family: var(--font-display);
      font-size: 0.85rem;
      letter-spacing: -0.01em;
      color: var(--paper-warm-40);
    }

    .response-outcome {
      font-family: var(--font-body);
      font-style: italic;
      font-size: 0.82rem;
      letter-spacing: 0.04em;
      color: var(--paper-warm-72);
      display: flex;
      align-items: center;
      gap: 0.5rem;
    }

    .outcome-dot {
      width: 5px; height: 5px;
      border-radius: 50%;
      flex-shrink: 0;
      background: var(--paper-warm-40);
    }

    .outcome-dot.positive { background: #6dae8a; }
    .outcome-dot.negative { background: #b97070; }
    .outcome-dot.scope    { background: var(--accent-blue); }

    .response-explanation {
      font-family: var(--font-body);
      font-size: 1rem;
      line-height: 1.72;
      color: var(--paper-warm);
      max-width: 58ch;
    }
    .response-explanation strong {
      font-weight: 500;
      color: var(--paper-warm);
    }

    /* 4-part structured explanation */
    .expl-verdict {
      font-family: var(--font-display);
      font-size: 1.15rem;
      color: var(--paper-warm);
      margin-bottom: 1rem;
      line-height: 1.3;
    }
    .expl-section {
      margin-bottom: 0.9rem;
    }
    .expl-label {
      font-family: var(--font-body);
      font-size: 0.72rem;
      letter-spacing: 0.1em;
      text-transform: uppercase;
      color: var(--paper-warm-40);
      margin-bottom: 0.2rem;
    }
    .expl-body {
      font-family: var(--font-body);
      font-size: 0.97rem;
      line-height: 1.68;
      color: var(--paper-warm);
    }
    .expl-body strong { font-weight: 500; }
    .expl-next-step {
      border-left: 2px solid var(--paper-warm-40);
      padding-left: 0.85rem;
      margin-top: 1rem;
    }

    .path-verified-badge {
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      font-family: var(--font-body);
      font-size: 0.72rem;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      padding: 0.2rem 0.6rem;
      border-radius: 2px;
      margin-bottom: 0.75rem;
    }
    .path-verified-badge.verified {
      color: #6b9e78;
      border: 1px solid #6b9e78;
    }
    .path-verified-badge.indicative {
      color: var(--paper-warm-40);
      border: 1px solid var(--paper-warm-40);
    }

    /* Hard-stop / out-of-scope */
    .scope-card {
      padding: 1.4rem 1.8rem;
      margin-top: 0.25rem;
      transform: rotate(-0.5deg);
      max-width: 420px;
    }

    .scope-card .scope-label {
      font-family: var(--font-body);
      font-size: 0.65rem;
      letter-spacing: 0.1em;
      text-transform: uppercase;
      font-weight: 500;
      border-bottom: 1.5px solid var(--ink-charcoal-deep);
      padding-bottom: 0.4rem;
      margin-bottom: 0.75rem;
      color: rgba(31,29,27,0.5);
    }

    .scope-card .scope-body {
      font-family: var(--font-body);
      font-size: 0.9rem;
      line-height: 1.6;
      color: rgba(31,29,27,0.85);
    }

    .scope-card .scope-body strong {
      font-weight: 500;
      color: var(--ink-charcoal-deep);
    }

    /* ── Audit / reasoning trail ── */
    .audit-toggle {
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      font-family: var(--font-body);
      font-size: 0.78rem;
      letter-spacing: 0.05em;
      color: var(--paper-warm-40);
      cursor: pointer;
      background: none;
      border: none;
      padding: 0;
      transition: color 180ms;
      position: relative;
      text-decoration: none;
    }

    .audit-toggle::after {
      content: '';
      position: absolute;
      bottom: -1px;
      left: 0; right: 0;
      height: 1px;
      background: currentColor;
      transform-origin: left center;
      transform: scaleX(0);
      transition: transform 280ms ease-out;
    }

    .audit-toggle:hover { color: var(--paper-warm-72); }
    .audit-toggle:hover::after { transform: scaleX(1); }

    .audit-toggle .tog-arrow {
      transition: transform 0.18s;
      display: inline-block;
    }

    .audit-toggle.open .tog-arrow { transform: rotate(90deg); }

    .audit-panel {
      display: none;
      margin-top: 1.25rem;
    }

    .audit-panel.open { display: block; }

    .audit-paper {
      padding: 1.4rem 1.8rem;
      transform: rotate(-0.35deg);
    }

    .audit-section-title {
      font-family: var(--font-body);
      font-size: 0.62rem;
      letter-spacing: 0.1em;
      text-transform: uppercase;
      color: rgba(31,29,27,0.45);
      border-bottom: 1.5px solid rgba(31,29,27,0.15);
      padding-bottom: 0.35rem;
      margin-bottom: 0.85rem;
    }

    .path-step {
      display: flex;
      flex-wrap: wrap;
      align-items: baseline;
      gap: 0.4rem;
      margin-bottom: 0.5rem;
      font-family: var(--font-body);
      font-size: 0.82rem;
      line-height: 1.4;
      color: rgba(31,29,27,0.8);
    }

    .step-arrow { color: rgba(31,29,27,0.35); font-style: normal; }

    .step-source {
      font-size: 0.68rem;
      color: rgba(31,29,27,0.4);
      letter-spacing: 0.02em;
      margin-bottom: 0.65rem;
      margin-left: 0.2rem;
    }

    .fact-row {
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
      margin-top: 0.85rem;
      padding-top: 0.85rem;
      border-top: 1px solid rgba(31,29,27,0.1);
    }

    .fact-chip {
      font-family: var(--font-mono);
      font-size: 0.65rem;
      background: rgba(31,29,27,0.06);
      border: 1px solid rgba(31,29,27,0.12);
      color: rgba(31,29,27,0.55);
      padding: 2px 7px;
      letter-spacing: 0.01em;
    }

    .confidence-row {
      font-family: var(--font-body);
      font-size: 0.7rem;
      color: rgba(31,29,27,0.38);
      margin-top: 0.75rem;
      font-style: italic;
    }

    /* ── Typing indicator ── */
    .typing {
      display: flex;
      align-items: center;
      gap: 5px;
      padding: 1rem 1.3rem;
      width: fit-content;
    }

    .typing span {
      width: 4px; height: 4px;
      background: var(--paper-warm-40);
      border-radius: 50%;
      animation: bounce 1.2s infinite;
    }

    .typing span:nth-child(2) { animation-delay: 0.15s; }
    .typing span:nth-child(3) { animation-delay: 0.3s; }

    @keyframes bounce {
      0%, 80%, 100% { transform: translateY(0); }
      40%           { transform: translateY(-4px); }
    }

    /* ── Scope banner ── */
    .scope-banner {
      max-width: 680px;
      margin: 0 auto 1.4rem;
      display: flex;
      align-items: center;
      gap: 0.5rem;
      padding: 0.55rem 0.85rem;
      border: 1px solid rgba(146,180,200,0.35);
      border-radius: 8px;
      background: rgba(146,180,200,0.08);
      font-family: var(--font-body);
      font-size: 0.82rem;
      line-height: 1.45;
      color: var(--paper-warm);
    }
    .scope-banner strong { color: var(--accent-blue); font-weight: 400; }

    /* ── State selector ── */
    .state-row {
      max-width: 680px;
      margin: 0 auto 0.5rem;
      display: flex;
      align-items: center;
      gap: 0.5rem;
      font-family: var(--font-body);
      font-size: 0.8rem;
      color: var(--paper-warm-40);
    }
    .state-select {
      background: var(--ink-charcoal-deep);
      color: var(--paper-warm);
      border: 1px solid rgba(237,233,225,0.2);
      border-radius: 6px;
      padding: 0.3rem 0.5rem;
      font-family: var(--font-body);
      font-size: 0.8rem;
      cursor: pointer;
      outline: none;
    }
    .state-select:focus { border-color: var(--accent-blue); }
    .state-select.unset { border-color: rgba(224,122,95,0.6); color: #e07a5f; }

    /* ── Input bar ── */
    .input-bar {
      flex-shrink: 0;
      padding: 1rem clamp(1.2rem, 5vw, 2.5rem) 1.5rem;
      background: var(--ink-charcoal);
      border-top: 1px solid rgba(237,233,225,0.06);
    }

    .input-inner {
      max-width: 680px;
      margin: 0 auto;
      display: flex;
      align-items: flex-end;
      gap: 0;
      border-bottom: 1.5px solid rgba(237,233,225,0.2);
      transition: border-color 200ms;
    }

    .input-inner:focus-within {
      border-bottom-color: var(--paper-warm-72);
    }

    textarea {
      flex: 1;
      background: transparent;
      border: none;
      color: var(--paper-warm);
      font-family: var(--font-body);
      font-size: 1rem;
      line-height: 1.55;
      padding: 0.6rem 0 0.75rem;
      resize: none;
      outline: none;
      max-height: 140px;
      min-height: 40px;
      overflow-y: auto;
    }

    textarea::placeholder {
      color: var(--paper-warm-40);
      font-style: italic;
    }

    .send-btn {
      background: none;
      border: none;
      color: var(--paper-warm-40);
      cursor: pointer;
      padding: 0.4rem 0 0.75rem 0.75rem;
      flex-shrink: 0;
      transition: color 200ms;
      display: flex;
      align-items: center;
    }

    .send-btn:hover  { color: var(--paper-warm); }
    .send-btn:disabled { opacity: 0.25; cursor: not-allowed; }

    /* ── Main landmark ── */
    .main-content {
      display: flex;
      flex-direction: column;
      flex: 1;
      overflow: hidden;
    }

    /* ── Responsive ── */
    @media (max-width: 560px) {
      .examples-grid { grid-template-columns: 1fr; }
      .welcome-heading { font-size: 2rem; }
    }

    /* ── Feedback ── */
    .feedback-row {
      margin-top: 1.1rem;
      padding-top: 1rem;
      border-top: 1px solid rgba(237,233,225,0.06);
    }

    .feedback-toggle {
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      font-family: var(--font-body);
      font-size: 0.74rem;
      letter-spacing: 0.05em;
      color: var(--paper-warm-40);
      cursor: pointer;
      background: none;
      border: none;
      padding: 0;
      transition: color 180ms;
      text-decoration: underline;
      text-underline-offset: 3px;
      text-decoration-color: rgba(237,233,225,0.2);
    }

    .feedback-toggle:hover { color: rgba(185,112,112,0.9); }

    .feedback-panel { display: none; margin-top: 1rem; }
    .feedback-panel.open { display: block; }

    .feedback-form {
      padding: 1.2rem 1.6rem;
      transform: rotate(0.25deg);
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
    }

    .feedback-form-label {
      font-family: var(--font-body);
      font-size: 0.7rem;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: rgba(31,29,27,0.45);
    }

    .feedback-select, .feedback-textarea {
      font-family: var(--font-body);
      font-size: 0.85rem;
      background: rgba(31,29,27,0.04);
      border: 1px solid rgba(31,29,27,0.18);
      color: var(--ink-charcoal-deep);
      padding: 0.45rem 0.6rem;
      outline: none;
      width: 100%;
    }

    .feedback-select { cursor: pointer; }

    .feedback-textarea {
      border-bottom: 1.5px solid rgba(31,29,27,0.35);
      resize: vertical;
      min-height: 56px;
      line-height: 1.5;
    }

    .feedback-textarea::placeholder { color: rgba(31,29,27,0.35); font-style: italic; }

    .expected-outcome-row { display: none; flex-direction: column; gap: 0.5rem; }
    .expected-outcome-row.visible { display: flex; }

    .feedback-submit {
      align-self: flex-start;
      font-family: var(--font-body);
      font-size: 0.78rem;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      background: var(--ink-charcoal-deep);
      color: var(--paper-warm);
      border: none;
      padding: 0.45rem 1.1rem;
      cursor: pointer;
      transition: opacity 180ms;
    }

    .feedback-submit:hover { opacity: 0.8; }
    .feedback-submit:disabled { opacity: 0.3; cursor: not-allowed; }

    .feedback-confirm {
      font-family: var(--font-body);
      font-size: 0.8rem;
      line-height: 1.55;
      color: rgba(31,29,27,0.65);
      font-style: italic;
    }

    .feedback-confirm.positive { color: rgba(60,120,80,0.85); font-style: normal; font-size: 0.78rem; }

    /* ── Share ── */
    .share-row {
      display: flex;
      align-items: center;
      gap: 0.75rem;
      margin-bottom: 0.6rem;
    }
    .share-btn {
      font-family: var(--font-body);
      font-size: 0.74rem;
      letter-spacing: 0.05em;
      color: var(--paper-warm-40);
      cursor: pointer;
      background: none;
      border: none;
      padding: 0;
      transition: color 180ms;
      text-decoration: underline;
      text-underline-offset: 3px;
      text-decoration-color: rgba(237,233,225,0.2);
    }
    .share-btn:hover { color: var(--paper-warm-72); }
    .share-btn:disabled { opacity: 0.35; cursor: not-allowed; }
    .share-confirm {
      font-family: var(--font-body);
      font-size: 0.72rem;
      color: #6dae8a;
    }
  </style>
</head>
<body>

<div class="grain" aria-hidden="true"></div>

<header class="site-nav">
  <span class="nav-wordmark">CGLA-Legal. <span class="nav-beta">(Beta)</span></span>
  <a href="/about" class="nav-about-link">About &amp; Limitations</a>
</header>

<main class="main-content">
<div class="chat-wrap" id="chatWrap">
  <div class="chat-inner" id="chatInner">

    <div class="welcome" id="welcome">
      <h1 class="welcome-heading">Ask a legal question.</h1>
      <p class="welcome-sub">
        Answers grounded in South Australian and federal statute — no guessing.
        Tenancy, employment, family violence, consumer rights, debt.
        Every answer cites the law it came from.
      </p>
      <div class="scope-banner">
        <span aria-hidden="true">⚖️</span>
        <span>Covers <strong>South Australian state law</strong> plus <strong>federal (Australia-wide) law</strong> only.
        State-specific matters — tenancy, wills, criminal, workers comp — are answered for <strong>SA</strong>.
        Tell us your state below so we don't give you the wrong state's rules.</span>
      </div>
      <div>
        <p class="examples-label">Try asking</p>
        <div class="examples-grid">
          <div class="example-card paper-card" onclick="fill('My landlord gave me verbal notice to move out in 60 days. Is that valid?')">Verbal notice to vacate</div>
          <div class="example-card paper-card" onclick="fill('My landlord is asking for a $3000 bond on a $500/week property.')">Excessive bond</div>
          <div class="example-card paper-card" onclick="fill('I was fired after 4 months at a company with 300 employees. Can I make an unfair dismissal claim?')">Unfair dismissal</div>
          <div class="example-card paper-card" onclick="fill('Police came and issued an intervention order against my partner. Can he be excluded from the house?')">Intervention order</div>
          <div class="example-card paper-card" onclick="fill('My phone broke after 2 months and the retailer refuses to give me a refund, saying the warranty is void.')">Consumer guarantee</div>
          <div class="example-card paper-card" onclick="fill('I lost my job and cannot keep up with mortgage payments. Do I have any rights with my lender?')">Hardship notice</div>
          <div class="example-card paper-card" onclick="fill('A debt collector is chasing a debt from 2015. Do they still have the right to sue me?')">Statute-barred debt</div>
          <div class="example-card paper-card" onclick="fill('I earn $800/week and have minimal savings. My landlord is taking me to SACAT. Can I get legal aid?')">Legal aid eligibility</div>
        </div>
      </div>
    </div>

  </div>
</div>

<div class="input-bar">
  <div class="state-row">
    <label for="stateSelect">📍 I'm in:</label>
    <select id="stateSelect" class="state-select unset" onchange="onStateChange()">
      <option value="" disabled selected>Select your state…</option>
      <option value="SA">South Australia</option>
      <option value="VIC">Victoria</option>
      <option value="NSW">New South Wales</option>
      <option value="QLD">Queensland</option>
      <option value="WA">Western Australia</option>
      <option value="TAS">Tasmania</option>
      <option value="NT">Northern Territory</option>
      <option value="ACT">Australian Capital Territory</option>
    </select>
  </div>
  <div class="input-inner">
    <textarea
      id="input"
      placeholder="Describe your situation…"
      rows="1"
      onkeydown="handleKey(event)"
      oninput="autoResize(this)"
    ></textarea>
    <button class="send-btn" id="sendBtn" onclick="send()" title="Send (Cmd+Enter)">
      <svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
        <path d="M9 15V3M3 9l6-6 6 6"/>
      </svg>
    </button>
  </div>
</div>
</main>

<script>
  const POSITIVE_K = ['valid','eligible','entitled','granted','compensation','immediately','periodic','remedy','refund','owed','right_exists'];
  const NEGATIVE_K = ['invalid','unlawful','ineligible','denied','breach','unfair','out_of_time','barred','void','offence_committed'];

  function outcomeClass(outcome) {
    const o = (outcome || '').toLowerCase();
    if (o === 'outside_scope') return 'scope';
    if (NEGATIVE_K.some(k => o.includes(k))) return 'negative';
    if (POSITIVE_K.some(k => o.includes(k))) return 'positive';
    return '';
  }

  function outcomeLabel(outcome) {
    if (outcome === 'outside_scope') return 'Outside current scope';
    return outcome.replace(/_/g, ' ');
  }

  function escHtml(s) {
    return String(s)
      .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
      .replace(/"/g,'&quot;');
  }

  function renderMd(s) {
    return escHtml(s).replace(/\\*\\*(.+?)\\*\\*/g, '<strong>$1</strong>');
  }

  let msgId = 0;
  var _msgStore = {};
  var _currentQ = '';

  function toggleFeedback(id) {
    var panel = document.getElementById('fpanel-' + id);
    var tog   = document.getElementById('ftog-' + id);
    var open  = panel.classList.toggle('open');
    tog.textContent = open ? 'Hide' : 'Flag this answer';
  }

  function onFeedbackTypeChange(id) {
    var type = document.getElementById('ftype-' + id).value;
    var row  = document.getElementById('fexpected-row-' + id);
    if (type === 'wrong_outcome') {
      row.classList.add('visible');
    } else {
      row.classList.remove('visible');
    }
  }

  function submitFeedback(id) {
    var store = _msgStore[id];
    if (!store) return;
    var type     = document.getElementById('ftype-' + id).value;
    var text     = document.getElementById('ftext-' + id).value.trim();
    var expected = document.getElementById('fexpected-' + id) ? document.getElementById('fexpected-' + id).value.trim() : '';
    var btn      = document.getElementById('fbtn-' + id);
    var conf     = document.getElementById('fconfirm-' + id);
    btn.disabled = true;
    conf.textContent = 'Updating the graph...';
    conf.className   = 'feedback-confirm';

    var xhr = new XMLHttpRequest();
    xhr.open('POST', '/feedback', true);
    xhr.setRequestHeader('Content-Type', 'application/json');
    xhr.onload = function() {
      if (xhr.status >= 200 && xhr.status < 300) {
        conf.textContent = 'Thanks — saved for review.';
        conf.className   = 'feedback-confirm';
      } else {
        conf.textContent = 'Could not submit. Please try again.';
        btn.disabled = false;
      }
    };
    xhr.onerror = function() {
      conf.textContent = 'Could not submit. Please try again.';
      btn.disabled = false;
    };
    xhr.send(JSON.stringify({
      question:         store.question,
      outcome:          store.outcome,
      feedback_type:    type,
      expected:         text,
      expected_outcome: expected,
      raw_facts:        store.rawFacts || [],
      jurisdiction:     store.jurisdiction || 'SA',
    }));
  }

  function addUserMsg(text) {
    document.getElementById('welcome')?.remove();
    const el = document.createElement('div');
    el.className = 'msg msg-user';
    el.innerHTML = `<div class="bubble paper-card">${escHtml(text)}</div>`;
    document.getElementById('chatInner').appendChild(el);
    scrollBottom();
  }

  function addTyping() {
    const el = document.createElement('div');
    el.className = 'msg msg-system';
    el.id = 'typing';
    el.innerHTML = `<div class="typing"><span></span><span></span><span></span></div>`;
    document.getElementById('chatInner').appendChild(el);
    scrollBottom();
  }

  function removeTyping() {
    document.getElementById('typing')?.remove();
  }

  function renderExplanation(data) {
    var p = data.explanation_parts;
    if (p && p.verdict) {
      var html = '<div class="expl-verdict">' + renderMd(p.verdict) + '</div>';
      if (p.why) {
        html += '<div class="expl-section"><div class="expl-label">Why</div>'
             + '<div class="expl-body">' + renderMd(p.why) + '</div></div>';
      }
      if (p.means) {
        html += '<div class="expl-section"><div class="expl-label">What this means for you</div>'
             + '<div class="expl-body">' + renderMd(p.means) + '</div></div>';
      }
      if (p.next_step) {
        html += '<div class="expl-section expl-next-step"><div class="expl-label">Next step</div>'
             + '<div class="expl-body">' + renderMd(p.next_step) + '</div></div>';
      }
      return html;
    }
    return '<div class="response-explanation">' + renderMd(data.explanation || '') + '</div>';
  }

  function addSystemMsg(data, question) {
    const id = ++msgId;
    const cls      = outcomeClass(data.outcome);
    const label    = outcomeLabel(data.outcome);
    const expl     = data.explanation || '';
    const isScope  = data.outcome === 'outside_scope';

    // Store context for feedback and share
    _msgStore[id] = {
      question:         question || _currentQ,
      outcome:          data.outcome,
      rawFacts:         data.raw_facts || [],
      jurisdiction:     data.jurisdiction || 'SA',
      explanationParts: data.explanation_parts || null,
      sources:          data.sources || [],
      causalPath:       data.causal_path || [],
      pathVerified:     data.path_verified || false,
      asOf:             data.as_of || null,
    };

    var verifiedHtml = '';
    if (!isScope) {
      if (data.path_verified) {
        verifiedHtml = '<div class="path-verified-badge verified">✓ statute-verified path</div>';
      } else {
        var uc = data.unverified_count || 0;
        verifiedHtml = '<div class="path-verified-badge indicative">⚠ indicative · ' + uc + ' unverified edge' + (uc !== 1 ? 's' : '') + '</div>';
      }
    }

    var fid = id;
    var shareHtml = isScope ? '' : '<div class="share-row">'
      + '<button class="share-btn" id="sbtn-' + fid + '" onclick="shareResponse(' + fid + ')">↗ Share this answer</button>'
      + '<span class="share-confirm" id="sconfirm-' + fid + '"></span>'
      + '</div>';
    var feedbackHtml = shareHtml + '<div class="feedback-row">'
      + '<button class="feedback-toggle" id="ftog-' + fid + '" onclick="toggleFeedback(' + fid + ')">Flag this answer</button>'
      + '<div class="feedback-panel" id="fpanel-' + fid + '">'
      + '<div class="feedback-form paper-card">'
      + '<div class="audit-section-title">Report an issue</div>'
      + '<div class="feedback-form-label">What was wrong?</div>'
      + '<select id="ftype-' + fid + '" class="feedback-select" onchange="onFeedbackTypeChange(' + fid + ')">'
      + '<option value="wrong_outcome">Wrong outcome</option>'
      + '<option value="incomplete">Incomplete answer</option>'
      + '<option value="should_be_answerable">Should be answerable (was out of scope)</option>'
      + '<option value="law_changed">Law has changed</option>'
      + '<option value="other">Other</option>'
      + '</select>'
      + '<div class="expected-outcome-row" id="fexpected-row-' + fid + '">'
      + '<div class="feedback-form-label">What should the outcome have been? (e.g. notice_invalid, eligible)</div>'
      + '<input type="text" id="fexpected-' + fid + '" class="feedback-select" placeholder="e.g. notice_invalid" style="font-style:italic"/>'
      + '</div>'
      + '<div class="feedback-form-label">Additional detail (optional)</div>'
      + '<textarea id="ftext-' + fid + '" class="feedback-textarea" placeholder="What did you expect?"></textarea>'
      + '<button class="feedback-submit" id="fbtn-' + fid + '" onclick="submitFeedback(' + fid + ')">Submit feedback</button>'
      + '<div id="fconfirm-' + fid + '" class="feedback-confirm"></div>'
      + '</div></div></div>';

    let innerHtml = '';

    if (isScope) {
      // Hard-stop: paper card, no audit
      innerHtml = `
        <div class="scope-card paper-card">
          <div class="scope-label">Outside current scope</div>
          <div class="scope-body">${renderMd(expl)}</div>
        </div>
        ${feedbackHtml}`;
    } else {
      // Build audit trail
      let auditHtml = '';
      if (data.causal_path?.length || data.raw_facts?.length) {
        let pathHtml = '';
        if (data.causal_path?.length) {
          pathHtml += `<div class="audit-section-title">Causal reasoning</div>`;
          data.causal_path.forEach(step => {
            const src = step.source
              ? `<div class="step-source">${escHtml(step.source)}</div>`
              : '';
            pathHtml += `
              <div class="path-step">
                <span>${escHtml(step.cause.replace(/_/g,' '))}</span>
                <span class="step-arrow">→</span>
                <span>${escHtml(step.effect.replace(/_/g,' '))}</span>
              </div>${src}`;
          });
        }
        let factsHtml = '';
        if (data.raw_facts?.length) {
          factsHtml = `<div class="fact-row">` +
            data.raw_facts.map(f => `<span class="fact-chip">${escHtml(f)}</span>`).join('') +
            `</div>`;
        }
        const confHtml = data.confidence
          ? `<div class="confidence-row">Graph confidence: ${Math.round(data.confidence*100)}% · ${data.jurisdiction||'SA'} · ${data.as_of||'today'}</div>`
          : '';

        auditHtml = `
          <button class="audit-toggle" id="tog-${id}" onclick="toggleAudit(${id})">
            <span class="tog-arrow">›</span><span class="tog-label"> Show reasoning</span>
          </button>
          <div class="audit-panel" id="audit-${id}">
            <div class="audit-paper paper-card">
              ${pathHtml}${factsHtml}${confHtml}
            </div>
          </div>`;
      }

      innerHtml = `
        <div class="response-wrap">
          <span class="response-sender">CGLA-Legal.</span>
          <div class="response-outcome">
            <span class="outcome-dot ${cls}"></span>
            ${escHtml(label)}
          </div>
          ${verifiedHtml}
          <div id="expl-${id}">${renderExplanation(data)}</div>
          ${auditHtml}
          ${feedbackHtml}
        </div>`;
    }

    const el = document.createElement('div');
    el.className = 'msg msg-system';
    el.innerHTML = innerHtml;
    document.getElementById('chatInner').appendChild(el);
    scrollBottom();
    return id;
  }

  var _streamBuf = {};
  function appendExplanationChunk(id, text) {
    if (!_streamBuf[id]) _streamBuf[id] = '';
    _streamBuf[id] += text;
    var el = document.getElementById('expl-' + id);
    if (el) {
      el.innerHTML = renderMd(_streamBuf[id]);
      scrollBottom();
    }
  }

  function toggleAudit(id) {
    const tog   = document.getElementById(`tog-${id}`);
    const panel = document.getElementById(`audit-${id}`);
    const open  = panel.classList.toggle('open');
    tog.classList.toggle('open', open);
    // update label text (keep the arrow span)
    tog.querySelector('.tog-label').textContent = open ? ' Hide reasoning' : ' Show reasoning';
  }

  function scrollBottom() {
    requestAnimationFrame(() => {
      const wrap = document.getElementById('chatWrap');
      wrap.scrollTop = wrap.scrollHeight;
    });
  }

  function fill(text) {
    const inp = document.getElementById('input');
    inp.value = text;
    autoResize(inp);
    inp.focus();
  }

  function autoResize(el) {
    const prev = el.style.height;
    el.style.height = 'auto';
    const next = Math.min(el.scrollHeight, 140) + 'px';
    if (next !== prev) el.style.height = next;
  }

  async function shareResponse(id) {
    var store = _msgStore[id];
    if (!store) return;
    var btn  = document.getElementById('sbtn-' + id);
    var conf = document.getElementById('sconfirm-' + id);
    if (btn) btn.disabled = true;
    try {
      var resp = await fetch('/share', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          question:          store.question,
          outcome:           store.outcome,
          explanation_parts: store.explanationParts,
          sources:           store.sources,
          causal_path:       store.causalPath,
          jurisdiction:      store.jurisdiction,
          path_verified:     store.pathVerified,
          as_of:             store.asOf,
        }),
      });
      var result = await resp.json();
      var url = window.location.origin + '/share/' + result.share_id;
      try {
        await navigator.clipboard.writeText(url);
        if (conf) conf.textContent = 'Link copied!';
      } catch (_) {
        if (conf) conf.textContent = url;
      }
      setTimeout(() => {
        if (conf) conf.textContent = '';
        if (btn) btn.disabled = false;
      }, 4000);
    } catch (e) {
      if (conf) conf.textContent = 'Could not create link.';
      if (btn) btn.disabled = false;
    }
  }

  function handleKey(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  }

  function onStateChange() {
    var sel = document.getElementById('stateSelect');
    if (sel.value) {
      sel.classList.remove('unset');
      try { localStorage.setItem('cgla_state', sel.value); } catch (e) {}
      var lbl = document.querySelector('.state-row label');
      lbl.textContent = "📍 I'm in:";
      lbl.style.color = '';
    }
  }

  // Restore a previously chosen state so returning users aren't asked again.
  (function restoreState() {
    try {
      var saved = localStorage.getItem('cgla_state');
      if (saved) {
        var sel = document.getElementById('stateSelect');
        sel.value = saved;
        if (sel.value) sel.classList.remove('unset');
      }
    } catch (e) {}
  })();

  async function send() {
    var inp = document.getElementById('input');
    var q   = inp.value.trim();
    if (!q) return;

    var stateSel = document.getElementById('stateSelect');
    var state = stateSel.value;
    if (!state) {
      // Protect the silent majority: never answer without knowing the jurisdiction.
      stateSel.classList.add('unset');
      stateSel.focus();
      var lbl = document.querySelector('.state-row label');
      lbl.textContent = '📍 Please pick your state first →';
      lbl.style.color = '#e07a5f';
      return;
    }

    _currentQ = q;
    inp.value = '';
    autoResize(inp);
    document.getElementById('sendBtn').disabled = true;

    addUserMsg(q);
    addTyping();

    try {
      var resp = await fetch('/query', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({question: q, state: state}),
      });
      var data = await resp.json();
      removeTyping();
      addSystemMsg(data, q);
    } catch (err) {
      removeTyping();
      addSystemMsg({
        outcome: 'outside_scope',
        explanation: 'Server error — please try again in a moment.',
      }, q);
    } finally {
      document.getElementById('sendBtn').disabled = false;
      inp.focus();
    }
  }
</script>

</body>
</html>"""


SHARE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Shared answer — CGLA-Legal.</title>
  <link rel="preload" href="/static/fonts/WildPinesPark-Regular.woff2" as="font" type="font/woff2" crossorigin>
  <link rel="preload" href="/static/fonts/NotemakersMark-Regular.woff2" as="font" type="font/woff2" crossorigin>
  <style>
    @font-face {
      font-family: 'Wild Pines Park';
      src: url('/static/fonts/WildPinesPark-Regular.woff2') format('woff2'),
           url('/static/fonts/WildPinesPark-Regular.woff') format('woff');
      font-weight: 400; font-style: normal; font-display: swap;
    }
    @font-face {
      font-family: 'Notemakers Mark';
      src: url('/static/fonts/NotemakersMark-Regular.woff2') format('woff2'),
           url('/static/fonts/NotemakersMark-Regular.woff') format('woff');
      font-weight: 400; font-style: normal; font-display: swap;
    }
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    :root {
      --ink-charcoal:      #282624;
      --ink-charcoal-deep: #1F1D1B;
      --paper-warm:        #EDE9E1;
      --paper-warm-72:     rgba(237,233,225,0.72);
      --paper-warm-40:     #9a9693;
      --paper-bright:      #FAF7F1;
      --accent-blue:       #92B4C8;
      --font-display: 'Wild Pines Park', 'Georgia', serif;
      --font-body:    'Notemakers Mark', Georgia, serif;
    }
    html { font-size: 17px; -webkit-font-smoothing: antialiased; }
    body {
      font-family: var(--font-body);
      background: var(--ink-charcoal);
      color: var(--paper-warm);
      min-height: 100vh;
    }
    .grain {
      position: fixed; inset: 0; pointer-events: none; z-index: 9998;
      opacity: 0.06;
      background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='256' height='256'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.75' numOctaves='4' stitchTiles='stitch'/%3E%3CfeColorMatrix type='saturate' values='0'/%3E%3C/filter%3E%3Crect width='256' height='256' filter='url(%23n)'/%3E%3C/svg%3E");
      background-repeat: repeat; background-size: 256px 256px;
    }
    .site-nav {
      display: flex; align-items: center; justify-content: space-between;
      padding: 0 clamp(1.5rem, 5vw, 3.5rem); height: 4.5rem;
      border-bottom: 1px solid rgba(237,233,225,0.08);
    }
    .nav-wordmark {
      font-family: var(--font-display);
      font-size: clamp(1.15rem, 2vw, 1.4rem);
      letter-spacing: -0.025em; color: var(--paper-warm);
      text-decoration: none; font-weight: 400;
    }
    .nav-back {
      font-family: var(--font-body); font-size: 0.78rem;
      letter-spacing: 0.04em; color: var(--paper-warm-40);
      text-decoration: none;
      border: 1px solid rgba(237,233,225,0.18); border-radius: 2px;
      padding: 0.25rem 0.5rem; transition: color 0.15s, border-color 0.15s;
    }
    .nav-back:hover { color: var(--paper-warm); border-color: rgba(237,233,225,0.4); }
    .page-wrap {
      max-width: 680px; margin: 0 auto;
      padding: 3rem clamp(1.2rem, 5vw, 2.5rem) 5rem;
    }
    .share-badge {
      display: inline-block;
      font-family: var(--font-body); font-size: 0.68rem;
      letter-spacing: 0.1em; text-transform: uppercase;
      color: var(--paper-warm-40);
      border: 1px solid rgba(237,233,225,0.18); border-radius: 2px;
      padding: 0.2rem 0.6rem; margin-bottom: 2rem;
    }
    .question-bubble {
      background: var(--paper-bright);
      color: var(--ink-charcoal-deep);
      padding: 0.85rem 1.2rem;
      font-family: var(--font-body); font-size: 0.95rem; line-height: 1.6;
      box-shadow: 3px 5px 14px rgba(0,0,0,0.32), 0 1px 3px rgba(0,0,0,0.16);
      transform: rotate(0.3deg);
      margin-bottom: 2rem; max-width: 75%; margin-left: auto;
    }
    .response-sender {
      font-family: var(--font-display); font-size: 0.85rem;
      letter-spacing: -0.01em; color: var(--paper-warm-40);
      margin-bottom: 0.75rem;
    }
    .outcome-row {
      display: flex; align-items: center; gap: 0.5rem;
      font-style: italic; font-size: 0.82rem; letter-spacing: 0.04em;
      color: var(--paper-warm-72); margin-bottom: 0.75rem;
    }
    .outcome-dot {
      width: 5px; height: 5px; border-radius: 50%; flex-shrink: 0;
      background: var(--paper-warm-40);
    }
    .outcome-dot.positive { background: #6dae8a; }
    .outcome-dot.negative { background: #b97070; }
    .path-verified-badge {
      display: inline-flex; align-items: center; gap: 0.35rem;
      font-family: var(--font-body); font-size: 0.72rem;
      letter-spacing: 0.06em; text-transform: uppercase;
      padding: 0.2rem 0.6rem; border-radius: 2px; margin-bottom: 0.75rem;
    }
    .path-verified-badge.verified { color: #6b9e78; border: 1px solid #6b9e78; }
    .path-verified-badge.indicative { color: var(--paper-warm-40); border: 1px solid var(--paper-warm-40); }
    .expl-verdict {
      font-family: var(--font-display); font-size: 1.15rem;
      color: var(--paper-warm); margin-bottom: 1rem; line-height: 1.3;
    }
    .expl-section { margin-bottom: 0.9rem; }
    .expl-label {
      font-family: var(--font-body); font-size: 0.72rem;
      letter-spacing: 0.1em; text-transform: uppercase;
      color: var(--paper-warm-40); margin-bottom: 0.2rem;
    }
    .expl-body {
      font-family: var(--font-body); font-size: 0.97rem;
      line-height: 1.68; color: var(--paper-warm);
    }
    .expl-body strong { font-weight: 500; }
    .expl-next-step {
      border-left: 2px solid var(--paper-warm-40);
      padding-left: 0.85rem; margin-top: 1rem;
    }
    .sources-row {
      margin-top: 1.5rem; padding-top: 1rem;
      border-top: 1px solid rgba(237,233,225,0.06);
      font-family: var(--font-body); font-size: 0.72rem;
      letter-spacing: 0.04em; color: var(--paper-warm-40);
    }
    .sources-row span { display: block; margin-top: 0.3rem; }
    .cta {
      display: inline-block; margin-top: 2.5rem;
      font-family: var(--font-body); font-size: 0.82rem;
      letter-spacing: 0.06em; text-transform: uppercase;
      color: var(--paper-warm); background: none;
      border: 1px solid rgba(237,233,225,0.3); border-radius: 2px;
      padding: 0.6rem 1.2rem; text-decoration: none;
      transition: border-color 0.15s, color 0.15s;
    }
    .cta:hover { border-color: var(--paper-warm); }
  </style>
</head>
<body>
<div class="grain" aria-hidden="true"></div>
<header class="site-nav">
  <span class="nav-wordmark">CGLA-Legal.</span>
  <a href="/" class="nav-back">← Ask your own question</a>
</header>
<main class="page-wrap">
  <div class="share-badge">Shared answer</div>

  <div class="question-bubble">{{ question }}</div>

  <div class="response-sender">CGLA-Legal.</div>
  <div class="outcome-row">
    <span class="outcome-dot {{ dot_class }}"></span>
    {{ outcome_label }}
  </div>
  {% if path_verified %}
  <div class="path-verified-badge verified">✓ statute-verified path</div>
  {% else %}
  <div class="path-verified-badge indicative">⚠ indicative</div>
  {% endif %}

  {% if verdict %}
  <div class="expl-verdict">{{ verdict }}</div>
  {% endif %}
  {% if why %}
  <div class="expl-section">
    <div class="expl-label">Why</div>
    <div class="expl-body">{{ why }}</div>
  </div>
  {% endif %}
  {% if means %}
  <div class="expl-section">
    <div class="expl-label">What this means for you</div>
    <div class="expl-body">{{ means }}</div>
  </div>
  {% endif %}
  {% if next_step %}
  <div class="expl-section expl-next-step">
    <div class="expl-label">Next step</div>
    <div class="expl-body">{{ next_step }}</div>
  </div>
  {% endif %}

  {% if sources %}
  <div class="sources-row">
    Sources
    {% for s in sources %}<span>{{ s }}</span>{% endfor %}
  </div>
  {% endif %}

  <a href="/" class="cta">Ask your own question →</a>
</main>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(HTML)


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


ADMIN_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>CGLA-Legal — Feedback</title>
  <style>
    @font-face {
      font-family: 'Wild Pines Park';
      src: url('/static/fonts/WildPinesPark-Regular.woff2') format('woff2'),
           url('/static/fonts/WildPinesPark-Regular.woff') format('woff');
      font-weight: 400; font-style: normal;
    }
    @font-face {
      font-family: 'Notemakers Mark';
      src: url('/static/fonts/NotemakersMark-Regular.woff2') format('woff2'),
           url('/static/fonts/NotemakersMark-Regular.woff') format('woff');
      font-weight: 400; font-style: normal;
    }
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: 'Notemakers Mark', Georgia, serif; background: #1F1D1B;
           color: #EDE9E1; margin: 0; padding: 2rem; font-size: 15px; }
    h1 { font-family: 'Wild Pines Park', Georgia, serif; font-size: 1.6rem;
         margin-bottom: 0.4rem; font-weight: 400; }
    .sub { font-size: 0.8rem; color: rgba(237,233,225,0.4); margin-bottom: 2rem; }
    table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
    th { text-align: left; border-bottom: 1px solid rgba(237,233,225,0.15);
         padding: 0.5rem 0.75rem; font-size: 0.68rem; letter-spacing: 0.08em;
         text-transform: uppercase; color: rgba(237,233,225,0.45); }
    td { padding: 0.65rem 0.75rem; border-bottom: 1px solid rgba(237,233,225,0.06);
         vertical-align: top; }
    tr.pending td { background: rgba(237,233,225,0.03); }
    tr.applied td { opacity: 0.4; }
    .q { max-width: 220px; word-break: break-word; }
    .badge { display: inline-block; font-size: 0.65rem; letter-spacing: 0.05em;
             padding: 2px 7px; border: 1px solid currentColor; }
    .badge.wrong  { color: #b97070; }
    .badge.scope  { color: #92B4C8; }
    .badge.law    { color: #c9a56b; }
    .badge.other  { color: rgba(237,233,225,0.45); }
    .act-btn { background: none; border: 1px solid rgba(237,233,225,0.3); color: #EDE9E1;
               padding: 3px 9px; font-size: 0.7rem; cursor: pointer; font-family: inherit; }
    .act-btn:hover { background: rgba(237,233,225,0.08); }
    .act-btn.danger { border-color: rgba(185,112,112,0.45); color: rgba(185,112,112,0.85); }
    .act-btn.danger:hover { background: rgba(185,112,112,0.1); }
    .none { color: rgba(237,233,225,0.3); font-style: italic; }
    .flash { background: rgba(109,174,138,0.15); border: 1px solid rgba(109,174,138,0.3);
             padding: 0.6rem 1rem; margin-bottom: 1.5rem; font-size: 0.82rem;
             color: rgba(109,174,138,0.9); }
  </style>
</head>
<body>
<div style="display:flex;align-items:baseline;justify-content:space-between;margin-bottom:0.4rem">
  <h1>CGLA-Legal &middot; Feedback</h1>
  <a href="/admin/feedback/export.json" download="cgla_legal_feedback.json"
     style="font-family:inherit;font-size:0.75rem;color:rgba(237,233,225,0.5);
            border:1px solid rgba(237,233,225,0.2);padding:4px 12px;text-decoration:none">
    Export for graph expansion &darr;
  </a>
</div>
<p class="sub">{{ pending }} pending &middot; {{ total }} total &mdash; changes to the graph are live immediately</p>
{% if flash %}<div class="flash">{{ flash }}</div>{% endif %}
<table>
  <thead>
    <tr>
      <th>#</th><th>Date</th><th>Question</th><th>Reported outcome</th>
      <th>Expected</th><th>Type</th><th>Status</th><th>Actions</th>
    </tr>
  </thead>
  <tbody>
    {% for f in items %}
    <tr class="{{ 'applied' if f.applied else 'pending' }}">
      <td style="opacity:0.5;font-size:0.72rem">{{ f.id }}</td>
      <td style="white-space:nowrap;font-size:0.72rem;opacity:0.7">{{ f.created_at[:16] }}</td>
      <td class="q" style="font-size:0.8rem">{{ f.question[:100] }}{% if f.question|length > 100 %}&hellip;{% endif %}</td>
      <td style="font-size:0.75rem;opacity:0.8">{{ f.outcome.replace('_',' ') }}</td>
      <td class="q" style="font-size:0.78rem">
        {% if f.expected_outcome %}<strong>{{ f.expected_outcome }}</strong>{% endif %}
        {% if f.expected %}<br><span style="opacity:0.6">{{ f.expected[:80] }}</span>{% endif %}
        {% if not f.expected_outcome and not f.expected %}<span class="none">&mdash;</span>{% endif %}
      </td>
      <td>
        {% set cls = 'wrong' if f.feedback_type == 'wrong_outcome'
                     else 'scope' if f.feedback_type == 'should_be_answerable'
                     else 'law' if f.feedback_type == 'law_changed' else 'other' %}
        <span class="badge {{ cls }}">{{ f.type_label }}</span>
      </td>
      <td style="font-size:0.75rem">{{ 'Applied' if f.applied else 'Pending' }}</td>
      <td style="white-space:nowrap">
        {% if not f.applied %}
        <form method="POST" action="/admin/feedback/apply/{{ f.id }}" style="display:inline">
          <button class="act-btn" type="submit">Apply</button>
        </form>
        {% else %}
        <form method="POST" action="/admin/feedback/reverse/{{ f.id }}" style="display:inline">
          <button class="act-btn danger" type="submit">Reverse</button>
        </form>
        {% endif %}
      </td>
    </tr>
    {% endfor %}
  </tbody>
</table>
</body>
</html>"""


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

    return render_template_string(
        SHARE_HTML,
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
    return render_template_string(
        ADMIN_HTML, items=items, pending=pending, total=len(items), flash=""
    )


@app.route("/admin/feedback/apply/<int:feedback_id>", methods=["POST"])
@require_admin
def admin_apply_feedback(feedback_id: int):
    result  = _feedback.apply_to_graph(feedback_id, _cg)
    summary = result.get("summary", "Applied.")
    items   = _feedback.get_all(limit=200)
    pending = sum(1 for i in items if not i["applied"])
    return render_template_string(
        ADMIN_HTML, items=items, pending=pending, total=len(items), flash=summary
    )


@app.route("/admin/feedback/reverse/<int:feedback_id>", methods=["POST"])
@require_admin
def admin_reverse_feedback(feedback_id: int):
    result  = _feedback.reverse_feedback(feedback_id, _cg)
    summary = result.get("summary", "Reversed.")
    items   = _feedback.get_all(limit=200)
    pending = sum(1 for i in items if not i["applied"])
    return render_template_string(
        ADMIN_HTML, items=items, pending=pending, total=len(items), flash=summary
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


ABOUT_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>About CGLA-Legal</title>
  <style>
    @font-face {
      font-family: 'Wild Pines Park';
      src: url('/static/fonts/WildPinesPark-Regular.woff2') format('woff2'),
           url('/static/fonts/WildPinesPark-Regular.woff') format('woff');
      font-weight: 400; font-style: normal; font-display: block;
    }
    @font-face {
      font-family: 'Notemakers Mark';
      src: url('/static/fonts/NotemakersMark-Regular.woff2') format('woff2'),
           url('/static/fonts/NotemakersMark-Regular.woff') format('woff');
      font-weight: 400; font-style: normal; font-display: block;
    }
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    :root {
      --ink: #282624; --paper: #EDE9E1;
      --accent: #92B4C8;
      --font-display: 'Wild Pines Park', Georgia, serif;
      --font-body: 'Notemakers Mark', Georgia, serif;
    }
    html { font-size: 17px; -webkit-font-smoothing: antialiased; }
    body { background: var(--ink); color: var(--paper); font-family: var(--font-body); min-height: 100vh; }
    header {
      display: flex; align-items: center; gap: 1.25rem;
      padding: 0 2rem; height: 4.5rem;
      border-bottom: 1px solid rgba(237,233,225,0.10);
    }
    .nav-wordmark { font-family: var(--font-display); font-size: 1.25rem; letter-spacing: -0.025em; color: var(--paper); text-decoration: none; }
    .nav-beta { font-size: 0.75em; color: rgba(237,233,225,0.4); }
    .back-link {
      margin-left: auto; font-family: var(--font-body); font-size: 0.8rem; color: rgba(237,233,225,0.4);
      text-decoration: none; border: 1px solid rgba(237,233,225,0.15);
      padding: 0.25rem 0.6rem; border-radius: 2px;
    }
    .back-link:hover { color: var(--paper); border-color: rgba(237,233,225,0.4); }
    main { max-width: 680px; margin: 0 auto; padding: 3rem 2rem 5rem; }
    h1 { font-family: var(--font-display); font-size: 2rem; font-weight: 400; letter-spacing: -0.02em; margin-bottom: 0.4rem; }
    .tagline { font-family: var(--font-body); color: rgba(237,233,225,0.5); font-size: 0.88rem; letter-spacing: 0.04em; text-transform: uppercase; margin-bottom: 2.5rem; }
    h2 { font-family: var(--font-body); font-size: 0.78rem; font-weight: 400; letter-spacing: 0.08em;
         text-transform: uppercase; color: rgba(237,233,225,0.45);
         margin: 2.5rem 0 0.85rem; border-bottom: 1px solid rgba(237,233,225,0.08); padding-bottom: 0.4rem; }
    p { line-height: 1.75; margin-bottom: 1rem; color: rgba(237,233,225,0.85); font-size: 0.97rem; }
    ul { padding-left: 1.4rem; margin-bottom: 1rem; }
    li { line-height: 1.75; margin-bottom: 0.4rem; color: rgba(237,233,225,0.85); font-size: 0.97rem; }
    .disclaimer-box {
      background: rgba(237,233,225,0.04); border: 1px solid rgba(237,233,225,0.14);
      border-left: 3px solid var(--accent);
      border-radius: 3px; padding: 1.25rem 1.5rem; margin: 2rem 0;
    }
    .disclaimer-box p { margin-bottom: 0; }
    .domain-grid {
      display: grid; grid-template-columns: 1fr 1fr; gap: 0.4rem 1.5rem;
      margin-bottom: 1rem;
    }
    .domain-item { font-size: 0.93rem; color: rgba(237,233,225,0.72); line-height: 1.6; }
    .domain-item::before { content: "✓ "; color: var(--accent); }
    .contact { color: var(--accent); text-decoration: none; }
    .contact:hover { text-decoration: underline; }
  </style>
</head>
<body>
<header>
  <span class="nav-wordmark">CGLA-Legal. <span class="nav-beta">(Beta)</span></span>
  <a href="/" class="back-link">← Back</a>
</header>
<main>
  <h1>About CGLA-Legal</h1>
  <p class="tagline">Statute-grounded legal reasoning for SA and Australian federal law.</p>

  <div class="disclaimer-box">
    <p><strong>This tool provides legal information, not legal advice.</strong> It identifies what the law says about a described situation. It does not replace a lawyer. Always verify conclusions with a qualified legal professional before acting on them.</p>
  </div>

  <h2>What it is</h2>
  <p>CGLA-Legal is a rule-based reasoning system. When you describe your situation, it extracts the legally relevant facts and runs them through a causal graph of South Australian and Australian federal statute law. The graph follows if/then rules directly grounded in legislation — no guessing, no pattern matching on similar cases.</p>
  <p>Every conclusion is traceable: the causal path shown in each answer is the exact chain of legal rules that produced the outcome, with the statute section that each rule comes from.</p>

  <h2>What it can answer</h2>
  <div class="domain-grid">
    <span class="domain-item">Residential tenancy (SA)</span>
    <span class="domain-item">Unfair dismissal (federal)</span>
    <span class="domain-item">Wages &amp; entitlements (federal)</span>
    <span class="domain-item">Family violence / IVO (SA)</span>
    <span class="domain-item">Consumer guarantees (ACL)</span>
    <span class="domain-item">Wills &amp; estates (SA)</span>
    <span class="domain-item">Workers compensation (SA)</span>
    <span class="domain-item">Discrimination (SA)</span>
    <span class="domain-item">Debt &amp; hardship (federal)</span>
    <span class="domain-item">Social security / Centrelink</span>
    <span class="domain-item">Criminal basics (SA)</span>
    <span class="domain-item">Commercial leases (SA)</span>
    <span class="domain-item">Legal aid eligibility (SA)</span>
  </div>

  <h2>What it cannot do</h2>
  <ul>
    <li>It cannot give advice on strategy, litigation tactics, or what to say in court.</li>
    <li>It does not cover areas outside its 13 domains — immigration, family law property settlements, tax, and many others are not in scope.</li>
    <li>It cannot account for individual facts that change the legal outcome but aren't in your description.</li>
    <li>Statute law changes. While the graph is updated regularly, it may not reflect the most recent amendments. Always check the current version of an Act before relying on a citation.</li>
    <li>It cannot tell you whether you will win. It can tell you what the law says, not how a court or tribunal will apply it to your specific facts.</li>
  </ul>

  <h2>How answers are graded</h2>
  <p>Each answer shows a verification badge:</p>
  <ul>
    <li><strong>Statute-verified path</strong> — every edge in the causal chain has been matched to a specific statute section and confirmed against the legislation.</li>
    <li><strong>Indicative</strong> — the causal chain is legally plausible but one or more edges have not yet been individually verified against the statute text. These answers are more likely to be correct than a general search result, but should be verified before relying on them.</li>
  </ul>

  <h2>Limitations you should disclose to clients</h2>
  <ul>
    <li>This tool reasons about the general law, not your client's specific circumstances.</li>
    <li>It cannot assess credibility, evidence strength, or prospects of success.</li>
    <li>An "indicative" answer means the reasoning is plausible — not that the outcome is certain.</li>
    <li>Dates matter in law. The graph applies temporal filters (e.g. the 2021 SA tenancy notice period change) but complex retrospective questions may not be handled correctly.</li>
  </ul>

  <h2>Feedback</h2>
  <p>Every answer has a "Flag this answer" button. If the system gets something wrong, please use it. Wrong answers are logged and used to improve the graph. You can also email <a href="mailto:hello@commonai.com.au" class="contact">hello@commonai.com.au</a> with feedback.</p>

  <h2>Built by</h2>
  <p>CGLA-Legal is a research project by the Common. Team. It is not affiliated with or endorsed by Legal Aid SA, any Community Legal Centre, or any government body.</p>
</main>
</body>
</html>"""


@app.route("/about")
def about():
    return render_template_string(ABOUT_HTML)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    print(f"Graph: {_cg.edge_count} edges, {_cg.node_count} nodes")
    print(f"Pending feedback: {_feedback.count_pending()}")
    print(f"CGLA-Legal → http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
