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
    return escHtml(s).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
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
      // Full answer context: the reviewer sees exactly what this user saw,
      // citations included, without needing to reproduce the query.
      causal_path:      store.causalPath || [],
      as_of:            store.asOf || null,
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

    var cappedHtml = data.answered_with_available_facts
      ? '<div class="confirm-capped-banner">Answering with what we have — we weren\'t able to fully confirm every detail.</div>'
      : '';

    var missingHtml = '';
    if (isScope && (data.missing_fact_suggestions || []).length) {
      missingHtml = '<div class="missing-facts-section">'
        + '<div class="audit-section-title">This would help us answer</div>'
        + '<ul class="confirm-facts-list">'
        + data.missing_fact_suggestions.map(function(s) {
            return '<li>' + escHtml((s.missing_facts_plain || []).join(', ')) + '</li>';
          }).join('')
        + '</ul></div>';
    }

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
    var hasPath = (data.causal_path || []).length > 0;
    if (!isScope && hasPath) {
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
      + '<div class="feedback-form-label">Comments — what\'s wrong, or what did you expect?</div>'
      + '<textarea id="ftext-' + fid + '" class="feedback-textarea" placeholder="e.g. the correct section is s.62, not s.65 — bond lodgement sits in Division 2"></textarea>'
      + '<button class="feedback-submit" id="fbtn-' + fid + '" onclick="submitFeedback(' + fid + ')">Submit feedback</button>'
      + '<div id="fconfirm-' + fid + '" class="feedback-confirm"></div>'
      + '</div></div></div>';

    let innerHtml = '';

    if (isScope) {
      // Hard-stop: paper card, no audit
      innerHtml = `
        ${cappedHtml}
        <div class="scope-card paper-card">
          <div class="scope-label">Outside current scope</div>
          <div class="scope-body">${renderMd(expl)}</div>
          ${missingHtml}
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
          ${cappedHtml}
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

  // ── Confirm-before-answer loop ─────────────────────────────────────────────
  // Restate extracted facts, let the user confirm or correct them, loop until
  // confirmed (or the round cap is hit), then hand off to the normal
  // addSystemMsg() render path for the final answer.

  function confirmCardHtml(id, data, leadText) {
    const roundHint = data.round > 1
      ? `<div class="confirm-round-hint">Round ${data.round} of ${data.max_rounds}</div>`
      : '';
    const noEffectHtml = data.correction_had_no_effect
      ? `<div class="confirm-no-effect-notice">I wasn't able to change anything based on that — try naming the specific detail that's wrong, or click "Yes, that's right" to continue with what's shown below.</div>`
      : '';
    // Render each fact as a ticked checkbox so the user can directly untick any
    // that are wrong — a deterministic removal that doesn't depend on the LLM
    // re-interpreting a free-text correction (which often re-makes the mistake).
    const raw = data.raw_facts || [];
    const factsHtml = (data.restated_facts || [])
      .map((f, i) => `<li><label class="confirm-fact-item">`
        + `<input type="checkbox" class="confirm-fact-cb" data-fact="${escHtml(raw[i] || '')}" checked>`
        + `<span>${escHtml(f)}</span></label></li>`).join('');
    const openClass = data.correction_had_no_effect ? ' open' : '';
    return `
      ${roundHint}
      <div class="confirm-lead">${escHtml(leadText)}</div>
      ${noEffectHtml}
      <ul class="confirm-facts-list confirm-facts-checklist">${factsHtml}</ul>
      <div class="confirm-hint">Untick anything that doesn't apply, then confirm. Use "Add or fix a detail" for anything missing.</div>
      <div class="confirm-actions">
        <button class="confirm-yes-btn" id="cyes-${id}" onclick="confirmFacts(${id})">Confirm &amp; get answer</button>
        <button class="confirm-no-btn" id="cno-${id}" onclick="toggleCorrection(${id})">Add or fix a detail</button>
      </div>
      <div class="confirm-correction-box${openClass}" id="cbox-${id}">
        <textarea id="ctext-${id}" class="confirm-correction-input" placeholder="What's wrong or missing?"></textarea>
        <button class="confirm-submit-btn" id="csubmit-${id}" onclick="correctFacts(${id})">Submit correction</button>
      </div>`;
  }

  function addConfirmMsg(data, question) {
    const id = ++msgId;
    _msgStore[id] = { question: question || _currentQ, confirmToken: data.confirm_token };

    const el = document.createElement('div');
    el.className = 'msg msg-system';
    el.id = 'msgwrap-' + id;
    el.innerHTML = `<div class="confirm-card paper-card" id="confirm-${id}">`
      + confirmCardHtml(id, data, "Here's what I understood — is this right?")
      + `</div>`;
    document.getElementById('chatInner').appendChild(el);
    scrollBottom();
    return id;
  }

  function toggleCorrection(id) {
    var box = document.getElementById('cbox-' + id);
    box.classList.toggle('open');
    if (box.classList.contains('open')) {
      document.getElementById('ctext-' + id).focus();
    }
  }

  function setConfirmBusy(id, busy) {
    var wrap = document.getElementById('confirm-' + id);
    if (wrap) wrap.classList.toggle('busy', busy);
    ['cyes-' + id, 'cno-' + id, 'csubmit-' + id].forEach(function (btnId) {
      var b = document.getElementById(btnId);
      if (b) b.disabled = busy;
    });
  }

  async function confirmFacts(id) {
    var store = _msgStore[id];
    if (!store || !store.confirmToken) return;
    // Collect only the facts the user left ticked — a direct, deterministic
    // removal of anything they unticked as wrong.
    var selected = Array.prototype.slice
      .call(document.querySelectorAll('#confirm-' + id + ' .confirm-fact-cb'))
      .filter(function (cb) { return cb.checked; })
      .map(function (cb) { return cb.getAttribute('data-fact'); })
      .filter(function (f) { return f; });
    setConfirmBusy(id, true);
    try {
      var resp = await fetch('/query/confirm', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({confirm_token: store.confirmToken, action: 'confirm', facts: selected}),
      });
      handleConfirmResponse(id, await resp.json());
    } catch (err) {
      handleConfirmResponse(id, {outcome: 'outside_scope', explanation: 'Server error — please try again in a moment.'});
    }
  }

  async function correctFacts(id) {
    var store = _msgStore[id];
    if (!store || !store.confirmToken) return;
    var text = document.getElementById('ctext-' + id).value.trim();
    if (!text) return;
    setConfirmBusy(id, true);
    try {
      var resp = await fetch('/query/confirm', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({confirm_token: store.confirmToken, action: 'correct', correction_text: text}),
      });
      handleConfirmResponse(id, await resp.json());
    } catch (err) {
      handleConfirmResponse(id, {outcome: 'outside_scope', explanation: 'Server error — please try again in a moment.'});
    }
  }

  function handleConfirmResponse(id, data) {
    var store  = _msgStore[id] || {};
    var wrapEl = document.getElementById('msgwrap-' + id);

    if (data.status === 'pending_confirmation') {
      // Loop continues — re-render the same bubble in place rather than
      // stacking a near-duplicate "is this right?" bubble every round.
      store.confirmToken = data.confirm_token;
      var confirmEl = document.getElementById('confirm-' + id);
      if (confirmEl) {
        confirmEl.innerHTML = confirmCardHtml(id, data, "Thanks — here's the updated understanding. Is this right?");
        confirmEl.classList.remove('busy');
      }
      scrollBottom();
      return;
    }

    if (data.status === 'expired') {
      if (wrapEl) {
        wrapEl.innerHTML = '<div class="confirm-expired paper-card">'
          + escHtml(data.explanation || 'This confirmation expired — please ask your question again.')
          + '</div>';
      }
      return;
    }

    // Finalized — remove the confirm bubble and render the normal answer.
    if (wrapEl) wrapEl.remove();
    addSystemMsg(data, store.question);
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
      document.getElementById('stateLabel').textContent = 'Your state';
      sel.closest('.state-row').classList.remove('attention');
    }
  }

  // Show the "Aug 2026 update" notice once per browser, never again after dismissal.
  (function initUpdateNotice() {
    var FLAG = 'commonlaw_seen_update_aug_2026_v1';
    var overlay = document.getElementById('noticeOverlay');
    if (!overlay) return;

    function dismiss() {
      overlay.classList.remove('is-visible');
      try { localStorage.setItem(FLAG, '1'); } catch (e) {}
    }

    var alreadySeen = false;
    try { alreadySeen = !!localStorage.getItem(FLAG); } catch (e) {}
    if (!alreadySeen) {
      overlay.classList.add('is-visible');
    }

    var closeBtn = document.getElementById('noticeClose');
    var dismissBtn = document.getElementById('noticeDismissBtn');
    var viewBtn = document.getElementById('noticeViewBtn');
    if (closeBtn) closeBtn.addEventListener('click', dismiss);
    if (dismissBtn) dismissBtn.addEventListener('click', dismiss);
    if (viewBtn) viewBtn.addEventListener('click', dismiss);
    overlay.addEventListener('click', function (e) {
      if (e.target === overlay) dismiss();
    });
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && overlay.classList.contains('is-visible')) dismiss();
    });
  })();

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
      document.getElementById('stateLabel').textContent = 'Select your state first';
      stateSel.closest('.state-row').classList.add('attention');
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
      if (data.status === 'pending_confirmation') {
        addConfirmMsg(data, q);
      } else {
        addSystemMsg(data, q);
      }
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
