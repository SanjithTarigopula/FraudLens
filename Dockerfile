# Stage 1: Build React + Vite production bundle
FROM node:20-alpine AS frontend-builder

WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend/ ./
RUN npm run build

# Stage 2: Production Python + FastAPI runtime serving both /api/* and React SPA
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib_cache \
    FRAUDLENS_FRONTEND_DIST=/app/frontend/dist

WORKDIR /app

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/backend/requirements.txt

# Copy core ML modules, backend, dataset, and precomputed artifacts
COPY data_utils.py model.py history_db.py /app/
COPY ml /app/ml
COPY backend /app/backend
COPY data /app/data
COPY --from=frontend-builder /frontend/dist /app/frontend/dist

# Ensure runtime directories exist, verify backend imports, and verify pre-trained model bundle
RUN mkdir -p /tmp /app/data /app/ml/artifacts && \
    python -c "import sys; sys.path.insert(0, '/app'); sys.path.insert(0, '/app/backend'); import app.main; print('Verified FastAPI entrypoint imports.')" && \
    if [ -f /app/ml/artifacts/fraudlens_bundle.joblib ]; then \
      python -c "import joblib; b = joblib.load('/app/ml/artifacts/fraudlens_bundle.joblib'); assert {'baseline_model','balanced_model','results_baseline','results_balanced','y_test'}.issubset(b.keys())"; \
      echo "Verified existing trained model bundle /app/ml/artifacts/fraudlens_bundle.joblib."; \
    elif [ -f /app/data/creditcard.csv ]; then \
      python -c "from ml.artifacts.store import load_or_build_ml_bundle; load_or_build_ml_bundle()"; \
    else \
      echo "Dataset not baked into image; configure FRAUDLENS_DATASET_URL (downloaded to FRAUDLENS_DATA_PATH) at runtime."; \
    fi

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health', timeout=4)" || exit 1

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --app-dir /app/backend"]
