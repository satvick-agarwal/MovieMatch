"""
backend/app/api/models.py
==========================
Endpoint to expose evaluation metrics and model info (read-only About page).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/models", tags=["Models"])

REPO_ROOT   = Path(__file__).resolve().parent.parent.parent.parent  # backend/app/api/ → MovieMatch/
RESULTS_PATH = REPO_ROOT / "artifacts" / "dev" / "results.json"
MANIFEST_PATH = REPO_ROOT / "artifacts" / "dev" / "production_manifest.json"


class MetricsResponse(BaseModel):
    available: bool
    model_version: str | None = None
    experiment_note: str | None = None
    results: Any = None


@router.get("/metrics", response_model=MetricsResponse, tags=["Models"])
async def get_metrics():
    """
    Return saved evaluation metrics from the last experiment run.
    These are read-only offline results — not live production inference.
    """
    if not RESULTS_PATH.exists():
        return MetricsResponse(
            available=False,
            experiment_note=(
                "No results file found. "
                "Run: python scripts/run_experiment.py"
            ),
        )

    with open(RESULTS_PATH) as f:
        results = json.load(f)

    version = None
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH) as f:
            manifest = json.load(f)
        version = manifest.get("version")

    return MetricsResponse(
        available=True,
        model_version=version,
        experiment_note=(
            "Results from offline evaluation (Split A: historical-user, "
            "Split B: user-disjoint). These are not live production metrics."
        ),
        results=results,
    )

