"""Held-out model comparison metrics & curves routes."""

from fastapi import APIRouter
from app.schemas.fraud import ModelMetricsResponse
from app.services.ml_service import get_ml_service

router = APIRouter(prefix="/api/models", tags=["Models"])


@router.get("/metrics", response_model=ModelMetricsResponse)
def model_metrics():
    return get_ml_service().get_model_comparison()
