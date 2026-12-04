"""Single-transaction and dual-model prediction routes."""

from fastapi import APIRouter, HTTPException
from app.schemas.fraud import (
    ComparePredictionResponse,
    PromptParseRequest,
    PromptParseResponse,
    SinglePredictionResponse,
    TransactionPredictRequest,
)
from app.services.ml_service import get_ml_service

router = APIRouter(prefix="/api/predict", tags=["Predictions"])


@router.post("", response_model=SinglePredictionResponse)
def predict_single(payload: TransactionPredictRequest):
    try:
        return get_ml_service().predict_single(
            features=payload.features,
            model_key=payload.model_key,
            threshold=payload.threshold,
            row_index=payload.row_index,
            source_label=payload.source_label,
            save_to_history=payload.save_to_history,
        )
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err))


@router.post("/compare", response_model=ComparePredictionResponse)
def predict_compare(payload: TransactionPredictRequest):
    try:
        return get_ml_service().predict_both(
            features=payload.features,
            model_key=payload.model_key,
            threshold=payload.threshold,
            row_index=payload.row_index,
            source_label=payload.source_label,
            save_to_history=payload.save_to_history,
        )
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err))


@router.post("/parse-prompt", response_model=PromptParseResponse)
def parse_prompt(payload: PromptParseRequest):
    try:
        return get_ml_service().parse_prompt(
            prompt=payload.prompt,
            current_features=payload.current_features,
            model_key=payload.model_key,
        )
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err))
