#!/bin/bash
set -e

MODEL="${LLM_MODEL:-qwen2.5:1.5b}"
PORT="${PORT:-5001}"
WORKERS="${WEB_CONCURRENCY:-2}"
THREADS="${GUNICORN_THREADS:-4}"

# ── Ollama: local-dev fallback only ──────────────────────────
# Only start it when (a) no cloud LLM key is present AND (b) the binary exists.
# The production image ships without Ollama — OpenRouter is the production LLM,
# and the graph answers keyword-resolved questions with no LLM at all.
if [ -z "${OPENROUTER_API_KEY}" ] && [ -z "${ANTHROPIC_API_KEY}" ] && command -v ollama >/dev/null 2>&1; then
    echo "[startup] No cloud LLM key found — starting Ollama..."
    ollama serve &

    echo "[startup] Waiting for Ollama to be ready..."
    for i in $(seq 1 30); do
        curl -s http://localhost:11434/api/tags > /dev/null 2>&1 && break
        sleep 2
        echo "[startup] ... ($i/30)"
    done

    if ollama list 2>/dev/null | grep -q "${MODEL%%:*}"; then
        echo "[startup] Model '$MODEL' already cached — skipping pull."
    else
        echo "[startup] Pulling '$MODEL'..."
        ollama pull "$MODEL"
    fi
elif [ -z "${OPENROUTER_API_KEY}" ] && [ -z "${ANTHROPIC_API_KEY}" ]; then
    echo "[startup] No cloud LLM key and no Ollama binary — graph-only mode."
    echo "[startup] Keyword-resolved questions still work; LLM explanations degrade gracefully."
else
    echo "[startup] Cloud LLM key present — skipping Ollama."
fi

# ── Start Flask via gunicorn ──────────────────────────────────
# --preload: load the app (graph seed + parse) ONCE in the master, then fork —
#   workers share the graph pages copy-on-write instead of each re-seeding.
# --max-requests: recycle workers periodically as a leak guard.
echo "[startup] Launching gunicorn on port $PORT ($WORKERS workers × $THREADS threads)..."
exec gunicorn app:app \
    --bind "0.0.0.0:${PORT}" \
    --workers "$WORKERS" \
    --threads "$THREADS" \
    --preload \
    --timeout 120 \
    --max-requests 500 \
    --max-requests-jitter 50 \
    --access-logfile -
