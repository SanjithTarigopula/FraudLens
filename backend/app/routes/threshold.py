"""Interactive classification threshold simulation routes."""

from fastapi import APIRouter, HTTPException, Query
from app.schemas.fraud import ThresholdEvaluateResponse
from app.services.ml_service import get_ml_service

router = APIRouter(prefix="/api/threshold", tags=["Threshold Simulator"])


@router.get("/evaluate", response_model=ThresholdEvaluateResponse)
def evaluate_threshold(threshold: float = Query(default=0.50, ge=0.0, le=1.0)):
    try:
        return get_ml_service().evaluate_threshold(threshold)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err))
