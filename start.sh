#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ ! -x ".venv/bin/python" ]]; then
  echo "[ERROR] Virtual environment not found at .venv/bin/python."
  echo "Run: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt -r backend/requirements.txt"
  exit 1
fi

if [[ ! -d "frontend/node_modules" ]]; then
  echo "[ERROR] Frontend dependencies not installed in frontend/node_modules."
  echo "Run: cd frontend && npm install"
  exit 1
fi

BACKEND_PID=""
FRONTEND_PID=""
CLEANED_UP=0

cleanup() {
  if [[ "$CLEANED_UP" -eq 1 ]]; then
    return
  fi
  CLEANED_UP=1
  echo ""
  echo "Stopping FraudLens services..."
  if [[ -n "$FRONTEND_PID" ]] && kill -0 "$FRONTEND_PID" 2>/dev/null; then
    kill "$FRONTEND_PID" 2>/dev/null || true
    wait "$FRONTEND_PID" 2>/dev/null || true
  fi
  if [[ -n "$BACKEND_PID" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    kill "$BACKEND_PID" 2>/dev/null || true
    wait "$BACKEND_PID" 2>/dev/null || true
  fi
  echo "FraudLens stopped."
}

trap cleanup INT TERM EXIT

echo "Starting FraudLens Backend (FastAPI on http://localhost:8000)..."
.venv/bin/python backend/run.py &
BACKEND_PID=$!

echo "Starting FraudLens Frontend (Vite on http://localhost:5173)..."
npm --prefix frontend run dev &
FRONTEND_PID=$!

echo ""
echo "=========================================="
echo " FraudLens Local Development Running"
echo " Frontend : http://localhost:5173"
echo " API      : http://localhost:8000"
echo " API Docs : http://localhost:8000/docs"
echo " Press Ctrl+C to stop both servers."
echo "=========================================="
echo ""

wait "$BACKEND_PID" "$FRONTEND_PID"
