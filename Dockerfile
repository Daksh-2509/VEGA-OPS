# VEGA-OPS slim production image
# Zero-key offline-deterministic mode is the default: no network side effects.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install pinned dependencies first so the layer caches across source changes.
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY . .

# $PORT is respected by the cloud platform; local default is 8000.
EXPOSE 8000

# If neither LLM key is supplied, force the zero-key deterministic engine.
# The shell form keeps ${PORT:-8000} expansion native to the container.
CMD ["sh", "-c", "if [ -z \"$GROQ_API_KEY\" ] && [ -z \"$GEMINI_API_KEY\" ]; then export VEGA_OFFLINE_MODE=1; fi; exec python -m uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os,sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:'+os.getenv('PORT','8000')+'/health', timeout=3).status==200 else 1)"
