"""CGLA-Legal web interface — chatbot UI.

Usage:
  python3 app.py
  Open http://localhost:5001
"""

import os
from flask import Flask, render_template_string, request, jsonify

from causal_graph import LegalCausalGraph
from seed import seed_legal_priors
from query import query_legal_graph, OUT_OF_SCOPE_MESSAGE

app = Flask(__name__)

DB_PATH = os.path.join(os.path.dirname(__file__), "legal_graph.db")
MODEL = os.environ.get("LLM_MODEL", "qwen2.5-coder:7b")

_cg = LegalCausalGraph(db_path=DB_PATH)
if _cg.edge_count == 0:
    _cg.seed(seed_legal_priors())

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>CGLA-Legal. — Statute-grounded legal reasoning.</title>
  <style>
    @font-face {
      font-family: 'Wild Pines Park';
      src: url('/static/fonts/WildPinesPark-Regular.woff2') format('woff2'),
           url('/static/fonts/WildPinesPark-Regular.woff') format('woff');
      font-weight: 400;
      font-style: normal;
      font-display: block;
    }

    @font-face {
      font-family: 'Notemakers Mark';
      src: url('/static/fonts/NotemakersMark-Regular.woff2') format('woff2'),
           url('/static/fonts/NotemakersMark-Regular.woff') format('woff');
      font-weight: 400;
      font-style: normal;
      font-display: block;
    }

    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    :root {
      --ink-charcoal:      #282624;
      --ink-charcoal-deep: #1F1D1B;
      --paper-warm:        #EDE9E1;
      --paper-warm-72:     rgba(237,233,225,0.72);
      --paper-warm-40:     rgba(237,233,225,0.40);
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

    .nav-caption {
      font-family: var(--font-body);
      font-size: 0.78rem;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--paper-warm-40);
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

    /* ── Responsive ── */
    @media (max-width: 560px) {
      .examples-grid { grid-template-columns: 1fr; }
      .welcome-heading { font-size: 2rem; }
    }
  </style>
</head>
<body>

<div class="grain" aria-hidden="true"></div>

<header class="site-nav">
  <span class="nav-wordmark">CGLA-Legal.</span>
  <span class="nav-caption">SA &amp; Federal · Statute-grounded</span>
</header>

<div class="chat-wrap" id="chatWrap">
  <div class="chat-inner" id="chatInner">

    <div class="welcome" id="welcome">
      <h1 class="welcome-heading">Ask a legal question.</h1>
      <p class="welcome-sub">
        Answers grounded in South Australian and federal statute — no guessing.
        Tenancy, employment, family violence, consumer rights, debt.
        Every answer cites the law it came from.
      </p>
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

  function addSystemMsg(data) {
    const id = ++msgId;
    const cls      = outcomeClass(data.outcome);
    const label    = outcomeLabel(data.outcome);
    const expl     = data.explanation || '';
    const isScope  = data.outcome === 'outside_scope';

    let innerHtml = '';

    if (isScope) {
      // Hard-stop: paper card, no Qwen, no audit
      innerHtml = `
        <div class="scope-card paper-card">
          <div class="scope-label">Outside current scope</div>
          <div class="scope-body">${renderMd(expl)}</div>
        </div>`;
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
          <div class="response-explanation">${renderMd(expl)}</div>
          ${auditHtml}
        </div>`;
    }

    const el = document.createElement('div');
    el.className = 'msg msg-system';
    el.innerHTML = innerHtml;
    document.getElementById('chatInner').appendChild(el);
    scrollBottom();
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

  function handleKey(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  }

  async function send() {
    const inp = document.getElementById('input');
    const q   = inp.value.trim();
    if (!q) return;

    inp.value = '';
    autoResize(inp);
    document.getElementById('sendBtn').disabled = true;

    addUserMsg(q);
    addTyping();

    try {
      const resp = await fetch('/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q }),
      });
      const data = await resp.json();
      removeTyping();
      addSystemMsg(data);
    } catch (err) {
      removeTyping();
      addSystemMsg({
        outcome: 'outside_scope',
        explanation: 'Connection error — is Ollama running? Try again in a moment.',
      });
    } finally {
      document.getElementById('sendBtn').disabled = false;
      inp.focus();
    }
  }
</script>

</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/query", methods=["POST"])
def query():
    data = request.get_json(force=True)
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({
            "outcome": "outside_scope",
            "explanation": OUT_OF_SCOPE_MESSAGE,
        })
    result = query_legal_graph(question, _cg, model=MODEL)
    return jsonify(result)


@app.route("/health")
def health():
    return jsonify({"status": "ok", "edges": _cg.edge_count, "nodes": _cg.node_count})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    print(f"Graph: {_cg.edge_count} edges, {_cg.node_count} nodes")
    print(f"CGLA-Legal → http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
