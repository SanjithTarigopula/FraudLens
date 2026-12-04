"""
backend/run.py
==============
Entrypoint for running the FraudLens FastAPI backend via Uvicorn.
Usage:
    .venv/bin/python backend/run.py
"""

import os
import sys
from pathlib import Path
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = Path(__file__).resolve().parent

for p in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    while p in sys.path:
        sys.path.remove(p)

# Keep BACKEND_DIR ahead of PROJECT_ROOT so `app` resolves to backend/app, not root app.py
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(BACKEND_DIR))

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=port,
        app_dir=str(BACKEND_DIR),
        reload=False,
    )
