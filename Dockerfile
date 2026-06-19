FROM python:3.11-slim

# System deps — curl + zstd required by Ollama installer
RUN apt-get update && apt-get install -y curl zstd && rm -rf /var/lib/apt/lists/*

# Install Ollama (official script, Linux x86_64 binary)
RUN curl -fsSL https://ollama.com/install.sh | sh

WORKDIR /app

# Install Python deps first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app
COPY . .

# Startup script
COPY start.sh /start.sh
RUN chmod +x /start.sh

CMD ["/start.sh"]
