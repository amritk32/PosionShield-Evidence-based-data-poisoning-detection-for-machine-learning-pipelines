"""HTTP routes for preprocessing recommendations and approved execution."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from common.exceptions import AnalyticsError, DatasetNotFoundError
from data_preprocessing.service import (
    configure_preprocessing,
    execute_preprocessing,
)
from schemas.preprocessing_schema import (
    PreprocessingExecutionInput,
    PreprocessingInput,
    PreprocessingOutput,
    PreprocessingThresholds,
)

router = APIRouter(prefix="/preprocessing", tags=["preprocessing"])


class PreprocessingConfigurationRequest(BaseModel):
    """Public configuration request; analytics are loaded from storage."""

    dataset_id: str = Field(
        description="Dataset ID returned by the dataset upload endpoint."
    )
    thresholds: PreprocessingThresholds | None = None


@router.post("/configure", response_model=PreprocessingOutput)
def create_preprocessing_configuration(
    input: PreprocessingConfigurationRequest,
) -> PreprocessingOutput:
    """Fetch analytics by dataset ID and return editable pending recommendations."""
    try:
        return configure_preprocessing(
            PreprocessingInput(
                dataset_id=input.dataset_id,
                thresholds=input.thresholds or PreprocessingThresholds(),
            )
        )
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except AnalyticsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/execute", response_model=PreprocessingOutput)
def run_approved_preprocessing(
    input: PreprocessingExecutionInput,
) -> PreprocessingOutput:
    """Apply approved decisions after a leakage-safe train/test split."""
    try:
        return execute_preprocessing(input)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
