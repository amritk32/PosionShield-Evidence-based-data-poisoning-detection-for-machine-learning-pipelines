"""Thin analytics API routes."""

from fastapi import APIRouter, BackgroundTasks, HTTPException

from common.json_io import load_json
from common.paths import analytics_path, running_marker_path
from data_profiling_and_analytics.runner import run_analytics
from schemas.analytics_schema import DatasetAnalyticsInput, DatasetAnalyticsOutput

router = APIRouter(prefix="/analytics", tags=["analytics"])


def _run_analytics_and_clear_marker(input: DatasetAnalyticsInput) -> None:
    """Run analytics and always clear the in-progress marker."""
    marker = running_marker_path(input.dataset_id)
    try:
        run_analytics(input)
    finally:
        marker.unlink(missing_ok=True)


@router.post("/run", status_code=202)
def start_analytics(
    input: DatasetAnalyticsInput,
    background_tasks: BackgroundTasks,
) -> dict[str, str]:
    """Start an analytics run in the background."""
    marker = running_marker_path(input.dataset_id)
    marker.parent.mkdir(parents=True, exist_ok=True)
    try:
        marker.touch(exist_ok=False)
    except FileExistsError as exc:
        raise HTTPException(
            status_code=409,
            detail="An analytics run is already in progress for this dataset.",
        ) from exc

    background_tasks.add_task(_run_analytics_and_clear_marker, input)
    return {"dataset_id": input.dataset_id}


@router.get("/{dataset_id}", response_model=DatasetAnalyticsOutput | dict[str, str])
def read_analytics(
    dataset_id: str,
) -> DatasetAnalyticsOutput | dict[str, str]:
    """Return the running state or the latest analytics output."""
    marker = running_marker_path(dataset_id)
    if marker.is_file():
        return {"status": "running"}

    result_path = analytics_path(dataset_id)
    if not result_path.is_file():
        raise HTTPException(status_code=404, detail="Analytics output was not found.")
    try:
        return DatasetAnalyticsOutput.model_validate(load_json(result_path))
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Analytics output was not found.",
        ) from exc
