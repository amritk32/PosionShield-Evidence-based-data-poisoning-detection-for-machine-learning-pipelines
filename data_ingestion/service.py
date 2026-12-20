"""Dataset ingestion and metadata access."""

import csv
import hashlib
import logging
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

import pandas as pd

from common.exceptions import DatasetNotFoundError
from common.json_io import load_json, save_json
from common.paths import dataset_dir, info_path, source_path
from data_ingestion.config import MAX_FILE_SIZE_MB
from data_ingestion.validators import (
    read_column_names,
    read_dataset_csv,
    validate_column_names,
    validate_dataframe,
    validate_extension,
    validate_file_size,
    warn_unnamed_columns,
)
from schemas.ingestion_schema import DatasetInfo, DatasetUploadResponse

_CHUNK_SIZE = 1024 * 1024
logger = logging.getLogger(__name__)


def _stream_to_temp_file(file_stream: BinaryIO, path: Path) -> tuple[int, bool]:
    """Write upload chunks to disk, storing no more than the configured size."""
    max_size_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
    total_size = 0
    exceeded_limit = False

    with path.open("wb") as temporary_file:
        while chunk := file_stream.read(_CHUNK_SIZE):
            if not isinstance(chunk, bytes):
                raise TypeError("Upload stream must return bytes.")
            remaining = max_size_bytes - total_size
            if remaining > 0:
                temporary_file.write(chunk[:remaining])
            total_size += len(chunk)
            if total_size > max_size_bytes:
                exceeded_limit = True

    return total_size, exceeded_limit


def _sha256_file(path: Path) -> str:
    """Compute a file's SHA-256 checksum using bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def ingest_dataset(
    file_stream: BinaryIO,
    file_name: str,
    dataset_name: str,
    project_type: str | None = None,
) -> DatasetUploadResponse:
    """Validate an uploaded CSV and persist it with metadata when valid."""
    errors = validate_extension(file_name)
    warnings: list[str] = []

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="dataset-upload-",
            suffix=".csv",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)

        file_size, exceeded_limit = _stream_to_temp_file(file_stream, temporary_path)
        errors.extend(validate_file_size(file_size))

        dataframe: pd.DataFrame | None = None
        if not exceeded_limit:
            try:
                column_names = read_column_names(temporary_path)
            except (csv.Error, UnicodeDecodeError, OSError) as exc:
                errors.append(f"Unable to read CSV column names: {exc}")
                column_names = []

            warnings.extend(warn_unnamed_columns(column_names))
            errors.extend(validate_column_names(column_names))

            try:
                dataframe = read_dataset_csv(temporary_path)
            except pd.errors.EmptyDataError:
                errors.append("Dataset must not be empty.")
                dataframe = None
            except (pd.errors.ParserError, UnicodeDecodeError, ValueError, OSError) as exc:
                errors.append(f"Unable to parse CSV: {exc}")
                dataframe = None

            if dataframe is not None:
                errors.extend(validate_column_names(list(dataframe.columns)))
                shape_errors, dataframe_warnings = validate_dataframe(dataframe)
                errors.extend(shape_errors)
                warnings.extend(dataframe_warnings)

        if errors:
            logger.warning("Dataset upload rejected with %d validation error(s).", len(errors))
            return DatasetUploadResponse(
                is_valid=False,
                dataset=None,
                errors=errors,
                warnings=warnings,
            )

        if temporary_path is None:
            raise RuntimeError("Temporary upload file was not created.")
        if dataframe is None:
            raise RuntimeError("Validated dataset is unavailable.")

        dataset_id = str(uuid4())
        destination_dir = dataset_dir(dataset_id)
        destination_dir.mkdir(parents=True, exist_ok=False)
        destination = source_path(dataset_id)
        checksum = _sha256_file(temporary_path)
        shutil.move(str(temporary_path), destination)
        temporary_path = None
        os.chmod(destination, 0o444)

        dataset_info = DatasetInfo(
            dataset_id=dataset_id,
            dataset_name=dataset_name,
            project_type=project_type,
            file_name=file_name,
            row_count=int(len(dataframe.index)),
            column_count=int(len(dataframe.columns)),
            column_names=[str(column) for column in dataframe.columns],
            checksum=checksum,
            uploaded_at=datetime.now(timezone.utc),
        )
        save_json(info_path(dataset_id), dataset_info.model_dump(mode="json"))
        logger.info("Dataset %s was ingested.", dataset_id)
        return DatasetUploadResponse(
            is_valid=True,
            dataset=dataset_info,
            errors=[],
            warnings=warnings,
        )
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def get_dataset_info(dataset_id: str) -> DatasetInfo:
    """Load dataset metadata from storage."""
    metadata_path = info_path(dataset_id)
    if not metadata_path.is_file():
        raise DatasetNotFoundError(f"Dataset '{dataset_id}' was not found.")
    return DatasetInfo.model_validate(load_json(metadata_path))


def load_dataset(dataset_id: str) -> pd.DataFrame:
    """Load the original CSV data for a dataset."""
    csv_path = source_path(dataset_id)
    if not csv_path.is_file():
        raise DatasetNotFoundError(f"Dataset '{dataset_id}' was not found.")
    return read_dataset_csv(csv_path)


def validate_target(dataset_info: DatasetInfo, target_column: str) -> list[str]:
    """Validate that a target column exists and contains at least one value."""
    errors: list[str] = []
    if target_column not in dataset_info.column_names:
        return [f"Target column '{target_column}' does not exist in the dataset."]

    dataframe = load_dataset(dataset_info.dataset_id)
    if bool(dataframe[target_column].isna().all()):
        errors.append(f"Target column '{target_column}' must not be entirely null.")
    return errors
