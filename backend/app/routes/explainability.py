"""Explainable AI local & global feature attribution routes."""

from fastapi import APIRouter, HTTPException
from app.schemas.fraud import ExplainRequest, ExplainResponse
from app.services.ml_service import get_ml_service

router = APIRouter(prefix="/api/explain", tags=["Explainability"])


@router.post("", response_model=ExplainResponse)
def explain_transaction(payload: ExplainRequest):
    try:
        return get_ml_service().explain_transaction(
            features=payload.features,
            model_key=payload.model_key,
            top_k=payload.top_k,
        )
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err))
