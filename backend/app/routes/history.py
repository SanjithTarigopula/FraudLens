"""Persistent SQLite transaction analysis history routes."""

from fastapi import APIRouter, HTTPException, Query
from app.database.repository import (
    clear_analysis_history,
    get_analysis_record,
    get_history_summary,
    list_analysis_records,
)
from app.schemas.fraud import (
    ClearHistoryResponse,
    HistoryListResponse,
    HistoryRecordResponse,
    HistorySummaryResponse,
)

router = APIRouter(prefix="/api/history", tags=["Analysis History"])


@router.get("", response_model=HistoryListResponse)
def get_history(
    search: str = Query(default="", max_length=120),
    prediction: str = Query(default="All", pattern="^(All|Fraud|Legitimate)$"),
    limit: int = Query(default=200, ge=1, le=500),
):
    records = list_analysis_records(search_query=search, prediction_filter=prediction, limit=limit)
    summary = get_history_summary(recent_limit=5)
    return {"records": records, "summary": summary}


@router.get("/summary", response_model=HistorySummaryResponse)
def get_summary():
    return get_history_summary(recent_limit=5)


@router.get("/{analysis_id}", response_model=HistoryRecordResponse)
def get_history_detail(analysis_id: str):
    rec = get_analysis_record(analysis_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Analysis ID '{analysis_id}' not found.")
    return rec


@router.delete("", response_model=ClearHistoryResponse)
def delete_history():
    deleted = clear_analysis_history()
    return {"cleared_count": deleted}
