#!/bin/bash
set -e

MODEL="${LLM_MODEL:-qwen2.5:1.5b}"
PORT="${PORT:-5001}"

# ── Ollama is only needed when no cloud LLM key is present ───
if [ -z "${OPENROUTER_API_KEY}" ] && [ -z "${ANTHROPIC_API_KEY}" ]; then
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
else
    echo "[startup] Cloud LLM key present — skipping Ollama."
fi

# ── Start Flask via gunicorn ──────────────────────────────────
echo "[startup] Launching gunicorn on port $PORT..."
exec gunicorn app:app \
    --bind "0.0.0.0:${PORT}" \
    --workers 1 \
    --timeout 120 \
    --access-logfile -
