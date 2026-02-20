FROM python:3.11-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy ML source so backend can import it
COPY ml/ /app/ml/
COPY ml/requirements.txt /tmp/ml_requirements.txt
RUN pip install --no-cache-dir -r /tmp/ml_requirements.txt

# Backend deps
COPY backend/requirements.txt /tmp/backend_requirements.txt
RUN pip install --no-cache-dir -r /tmp/backend_requirements.txt

# Download spaCy model
RUN python -m spacy download en_core_web_sm || true

# Copy backend source
COPY backend/ /app/backend/
COPY backend/models/ /app/backend/models/ 2>/dev/null || true

ENV PYTHONPATH=/app
WORKDIR /app/backend

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
