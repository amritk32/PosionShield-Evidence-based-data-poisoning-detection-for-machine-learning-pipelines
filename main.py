"""FastAPI application entry point."""

from fastapi import FastAPI

from api.analytics import router as analytics_router
from api.datasets import router as datasets_router
from api.preprocessing import router as preprocessing_router

app = FastAPI(title="PoisonShield API")
app.include_router(datasets_router)
app.include_router(analytics_router)
app.include_router(preprocessing_router)