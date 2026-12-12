"""Gated, local-only loader for network ML proof-of-concept inference.

Never expose this endpoint on an untrusted network. Configuring a demo key is
necessary but not sufficient for production authentication or authorization.
"""
import os
import secrets
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from ml.network_inference import load_ensemble

router = APIRouter(prefix="/api/v1/network", tags=["network-research"])


class NetworkRequest(BaseModel):
    flows: list[dict[str, float]] = Field(min_length=1, max_length=10)


@lru_cache(maxsize=1)
def _ensemble_for(project_root: str):
    return load_ensemble(project_root)


@router.post("/analyze")
def analyze_network(
    request: NetworkRequest,
    x_guard_demo_key: Annotated[str | None, Header()] = None,
):
    configured_key = os.getenv("GUARD_DEMO_API_KEY", "")
    project_root = os.getenv("GUARD_MODEL_ROOT", "")
    if not configured_key or not project_root:
        raise HTTPException(status_code=503, detail="Network model service is not configured")
    if x_guard_demo_key is None or not secrets.compare_digest(x_guard_demo_key, configured_key):
        raise HTTPException(status_code=401, detail="Invalid demo key")
    if not Path(project_root).is_dir():
        raise HTTPException(status_code=503, detail="Configured model root is unavailable")
    try:
        engine = _ensemble_for(project_root)
    except (FileNotFoundError, KeyError, ValueError, RuntimeError, ImportError) as exc:
        raise HTTPException(status_code=503, detail="Trusted artifacts could not be loaded") from exc
    expected = set(engine.feature_names)
    if any(set(row) != expected for row in request.flows):
        raise HTTPException(status_code=422, detail="Each flow must contain exactly the configured 70 features")
    rows = []
    for flow in request.flows:
        row = [flow[column] for column in engine.feature_names]
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in row):
            raise HTTPException(status_code=422, detail="Feature values must be numeric")
        rows.append(row)
    matrix = np.asarray(rows, dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise HTTPException(status_code=422, detail="All feature values must be finite")
    try:
        detections = engine.analyze(matrix)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail="Feature processing failed") from exc
    return {
        "model_status": "research_only",
        "model_count": 3,
        "detections": detections,
        "notice": "No real-time flow extraction, zero-day validation, or calibrated production risk scores.",
    }
