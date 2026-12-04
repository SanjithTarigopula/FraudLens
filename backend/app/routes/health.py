"""Health check route."""

from fastapi import APIRouter
from app.schemas.fraud import HealthResponse
from app.services.ml_service import get_ml_service

router = APIRouter(prefix="/api", tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check():
    return get_ml_service().health_status()
