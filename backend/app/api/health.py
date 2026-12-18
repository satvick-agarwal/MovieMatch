"""
backend/app/api/health.py
==========================
Health check endpoint.
"""
from fastapi import APIRouter
from pydantic import BaseModel

from ..services import neural_service

router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    coverage_note: str


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    return HealthResponse(
        status="ok",
        model_loaded=neural_service.is_loaded,
        model_version=neural_service.model_version,
        coverage_note=neural_service.coverage_note,
    )
