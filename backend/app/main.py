"""
backend/app/main.py
===================
Unified FastAPI application entrypoint:
- Serves all /api/* routes with strict priority
- Warm-loads ML dataset & authoritative pipelines on startup
- Configures environment-driven CORS
- Serves built React SPA (frontend/dist) with safe static resolution & SPA fallback
"""

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import sys

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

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

DEFAULT_LOCAL_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]


def _get_allowed_origins():
    raw = os.environ.get("CORS_ORIGINS", "").strip()
    if not raw:
        return DEFAULT_LOCAL_ORIGINS
    extra = [o.strip() for o in raw.split(",") if o.strip()]
    return list(dict.fromkeys(DEFAULT_LOCAL_ORIGINS + extra))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Warm-load dataset and authoritative ML pipelines once on startup
    get_ml_service()
    yield


app = FastAPI(
    title="FraudLens API",
    description="Imbalance-Aware Credit Card Fraud Detection API backed by Scikit-learn & SQLite.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_allowed_origins(),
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


# Register all /api/* routes before SPA static fallback
app.include_router(health.router)
app.include_router(dataset.router)
app.include_router(predictions.router)
app.include_router(models.router)
app.include_router(threshold.router)
app.include_router(batch.router)
app.include_router(explainability.router)
app.include_router(history.router)

FRONTEND_DIST_DIR = Path(
    os.environ.get("FRAUDLENS_FRONTEND_DIST", str(PROJECT_ROOT / "frontend" / "dist"))
).resolve()
FRONTEND_ASSETS_DIR = FRONTEND_DIST_DIR / "assets"

if FRONTEND_ASSETS_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_ASSETS_DIR)), name="frontend-assets")


@app.get("/{full_path:path}", include_in_schema=False)
async def serve_spa(full_path: str):
    """
    Serves built React static files and SPA fallback for nested routes, while
    ensuring unmatched /api/* routes always return 404 JSON instead of HTML.
    """
    if full_path == "api" or full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API endpoint not found.")

    index_file = FRONTEND_DIST_DIR / "index.html"
    if not index_file.is_file():
        return JSONResponse(
            status_code=200,
            content={
                "service": "FraudLens API",
                "status": "ok",
                "note": "Frontend production bundle not built. Run 'npm --prefix frontend run build' or start Vite at http://localhost:5173.",
            },
        )

    if full_path:
        try:
            candidate = (FRONTEND_DIST_DIR / full_path).resolve()
            candidate.relative_to(FRONTEND_DIST_DIR)
            if candidate.is_file():
                return FileResponse(candidate)
        except ValueError:
            raise HTTPException(status_code=404, detail="Not found.")

    return FileResponse(index_file)
