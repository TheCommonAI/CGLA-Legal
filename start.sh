#!/bin/bash
set -e

MODEL="${LLM_MODEL:-qwen2.5-coder:7b}"
PORT="${PORT:-5001}"

# ── 1. Start Ollama in background ────────────────────────────
echo "[startup] Starting Ollama..."
ollama serve &

# ── 2. Wait until Ollama is accepting connections ─────────────
echo "[startup] Waiting for Ollama to be ready..."
for i in $(seq 1 30); do
    curl -s http://localhost:11434/api/tags > /dev/null 2>&1 && break
    sleep 2
    echo "[startup] ... ($i/30)"
done

# ── 3. Pull model only if not already cached ─────────────────
#    (Railway volume at /root/.ollama persists models across deploys)
if ollama list 2>/dev/null | grep -q "${MODEL%%:*}"; then
    echo "[startup] Model '$MODEL' already cached — skipping pull."
else
    echo "[startup] Pulling '$MODEL' (first deploy — this takes a few minutes)..."
    ollama pull "$MODEL"
fi

# ── 4. Seed + train the graph if no db exists ─────────────────
DB_PATH="$(dirname "$0")/legal_graph.db"
if [ ! -f "$DB_PATH" ]; then
    echo "[startup] No graph db found — seeding and running 2000 training trials..."
    python3 main.py --fresh --trials 2000 --quiet || echo "[startup] Training failed — app will seed on first request."
else
    echo "[startup] Graph db found — skipping training."
fi

# ── 5. Start Flask via gunicorn ───────────────────────────────
echo "[startup] Launching gunicorn on port $PORT..."
exec gunicorn app:app \
    --bind "0.0.0.0:${PORT}" \
    --workers 1 \
    --timeout 180 \
    --access-logfile -
