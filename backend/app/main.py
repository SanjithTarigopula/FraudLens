"""
backend/app/main.py
===================
FastAPI application entrypoint with hardened CORS configuration, global
exception handling, startup model warm-up, and modular route registration.
"""

from contextlib import asynccontextmanager
import logging
from pathlib import Path
import sys

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
for p in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    while p in sys.path:
        sys.path.remove(p)
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(BACKEND_DIR))

from app.routes import (  # noqa: E402
    batch,
    dataset,
    explainability,
    health,
    history,
    models,
    predictions,
    threshold,
)
from app.services.ml_service import get_ml_service  # noqa: E402

logger = logging.getLogger("fraudlens.api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Warm-load dataset and authoritative ML pipelines once on startup
    get_ml_service()
    yield


app = FastAPI(
    title="FraudLens 2.0 API",
    description="Imbalance-Aware Credit Card Fraud Detection API backed by Scikit-learn & SQLite.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception):
    logger.exception("Unhandled exception in FraudLens API: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error while processing request."},
    )


app.include_router(health.router)
app.include_router(dataset.router)
app.include_router(predictions.router)
app.include_router(models.router)
app.include_router(threshold.router)
app.include_router(batch.router)
app.include_router(explainability.router)
app.include_router(history.router)
