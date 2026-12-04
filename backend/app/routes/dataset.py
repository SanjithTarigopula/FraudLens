"""Dataset statistics, preview, presets, and row sampling routes."""

from fastapi import APIRouter, HTTPException, Query
from app.schemas.fraud import (
    DatasetPresetsResponse,
    DatasetPreviewResponse,
    DatasetStatsResponse,
    SampleTransactionResponse,
)
from app.services.ml_service import get_ml_service

router = APIRouter(prefix="/api/dataset", tags=["Dataset"])


@router.get("/stats", response_model=DatasetStatsResponse)
def dataset_stats():
    return get_ml_service().get_dataset_stats()


@router.get("/preview", response_model=DatasetPreviewResponse)
def dataset_preview(
    class_filter: str = Query(default="all", pattern="^(all|legitimate|fraud)$"),
    limit: int = Query(default=25, ge=1, le=100),
):
    return get_ml_service().get_dataset_preview(class_filter=class_filter, limit=limit)


@router.get("/presets", response_model=DatasetPresetsResponse)
def dataset_presets():
    return {"presets": get_ml_service().get_presets()}


@router.get("/sample/{row_index}", response_model=SampleTransactionResponse)
def dataset_sample(row_index: int):
    try:
        return get_ml_service().get_sample_transaction(row_index)
    except ValueError as err:
        raise HTTPException(status_code=404, detail=str(err))
