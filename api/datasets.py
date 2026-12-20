"""Thin dataset API routes."""

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from common.exceptions import DatasetNotFoundError
from data_ingestion.service import get_dataset_info, ingest_dataset
from schemas.ingestion_schema import DatasetInfo, DatasetUploadResponse

router = APIRouter(prefix="/datasets", tags=["datasets"])


@router.post("", response_model=DatasetUploadResponse)
def upload_dataset(
    file: UploadFile = File(...),
    dataset_name: str = Form(...),
    project_type: str | None = Form(None),
) -> DatasetUploadResponse | JSONResponse:
    """Upload a CSV and return its validation result."""
    response = ingest_dataset(
        file.file,
        file.filename or "",
        dataset_name,
        project_type,
    )
    if not response.is_valid:
        return JSONResponse(
            status_code=422,
            content=response.model_dump(mode="json"),
        )
    return response


@router.get("/{dataset_id}", response_model=DatasetInfo)
def read_dataset_info(dataset_id: str) -> DatasetInfo:
    """Return stored metadata for one dataset."""
    try:
        return get_dataset_info(dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
