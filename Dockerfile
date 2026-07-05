FROM python:3.11-slim

# curl needed for the container healthcheck only. No Ollama in the production
# image: the LLM runs via OpenRouter (OPENROUTER_API_KEY), and the graph itself
# answers keyword-resolved questions with no LLM at all. This keeps the image
# ~150MB instead of ~2GB+ and makes builds/deploys fast.
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app (research/, tests, docs excluded via .dockerignore)
COPY . .

# Startup script
COPY start.sh /start.sh
RUN chmod +x /start.sh

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD curl -fsS "http://localhost:${PORT:-5001}/health" || exit 1

CMD ["/start.sh"]
