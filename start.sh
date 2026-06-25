#!/bin/bash
set -e

MODEL="${LLM_MODEL:-qwen2.5-coder:7b}"
PORT="${PORT:-5001}"

# ── Skip Ollama entirely when Anthropic API is available ─────
# Railway sets ANTHROPIC_API_KEY; no point starting a 7b model there.
if [ -n "$ANTHROPIC_API_KEY" ]; then
    echo "[startup] ANTHROPIC_API_KEY set — skipping Ollama (using Anthropic API)"
else
    # ── 1. Start Ollama in background ────────────────────────
    echo "[startup] Starting Ollama..."
    ollama serve &

    # ── 2. Wait until Ollama is accepting connections ─────────
    echo "[startup] Waiting for Ollama to be ready..."
    for i in $(seq 1 30); do
        curl -s http://localhost:11434/api/tags > /dev/null 2>&1 && break
        sleep 2
        echo "[startup] ... ($i/30)"
    done

    # ── 3. Pull model only if not already cached ─────────────
    if ollama list 2>/dev/null | grep -q "${MODEL%%:*}"; then
        echo "[startup] Model '$MODEL' already cached — skipping pull."
    else
        echo "[startup] Pulling '$MODEL' (first deploy — this takes a few minutes)..."
        ollama pull "$MODEL"
    fi
fi

# ── 4. Start Flask via gunicorn ──────────────────────────────
echo "[startup] Launching gunicorn on port $PORT..."
exec gunicorn app:app \
    --bind "0.0.0.0:${PORT}" \
    --workers 1 \
    --timeout 180 \
    --access-logfile -
