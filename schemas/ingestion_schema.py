"""Pydantic models for dataset ingestion."""

from datetime import datetime

from pydantic import BaseModel


class DatasetInfo(BaseModel):
    dataset_id: str
    dataset_name: str
    project_type: str | None = None
    file_name: str
    row_count: int
    column_count: int
    column_names: list[str]
    checksum: str
    uploaded_at: datetime


class DatasetUploadResponse(BaseModel):
    is_valid: bool
    dataset: DatasetInfo | None = None
    errors: list[str] = []
    warnings: list[str] = []
