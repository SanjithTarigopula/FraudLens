"""Batch CSV transaction scanner routes."""

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from app.schemas.fraud import BatchPredictResponse
from app.services.ml_service import get_ml_service

router = APIRouter(prefix="/api/batch", tags=["Batch Scanner"])
MAX_BATCH_CSV_BYTES = 10 * 1024 * 1024  # 10 MB safety limit


@router.post("/predict", response_model=BatchPredictResponse)
async def batch_predict(
    file: UploadFile = File(...),
    threshold: float = Form(default=0.50),
):
    if not (0.0 <= threshold <= 1.0):
        raise HTTPException(status_code=422, detail="Threshold must be between 0.0 and 1.0.")
    if file.filename and not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=422, detail="Only .csv files are supported for batch scanning.")
    try:
        contents = await file.read(MAX_BATCH_CSV_BYTES + 1)
        if len(contents) > MAX_BATCH_CSV_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Uploaded CSV exceeds the 10 MB limit. Please upload a smaller batch file.",
            )
        return get_ml_service().score_batch_csv(contents, threshold=threshold)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err))


@router.get("/sample-csv")
def sample_csv():
    csv_text = get_ml_service().generate_sample_batch_csv()
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="fraudlens_sample_batch.csv"'},
    )
