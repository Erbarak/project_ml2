"""FastAPI service: assign a zone's demand profile to a mobility type, and check drift.

Run:  uvicorn api.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field, field_validator  # noqa: E402

from almaty.drift import drift_report  # noqa: E402
from almaty.serving import MobilityClassifier, ProfileError, validate_profile  # noqa: E402

app = FastAPI(title="Hidden Districts of Almaty", version="1.0.0",
              description="Assigns a zone-level demand profile to a mobility type. "
                          "Synthetic city; group-level planning tool, never for individuals.")


@lru_cache(maxsize=1)
def get_model() -> MobilityClassifier:
    return MobilityClassifier.load()


class Profile(BaseModel):
    zone_id: str | None = Field(None, max_length=64, description="optional label, echoed back")
    weekday_shares: list[float] = Field(..., min_length=24, max_length=24,
                                        description="share of weekday demand per hour (sums to 1)")
    weekend_shares: list[float] = Field(..., min_length=24, max_length=24,
                                        description="share of weekend demand per hour (sums to 1)")

    @field_validator("weekday_shares", "weekend_shares")
    @classmethod
    def _check(cls, v):
        a = np.asarray(v, dtype=float)
        if not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
            raise ValueError("shares must be finite numbers in [0, 1]")
        if abs(a.sum() - 1.0) > 0.02:
            raise ValueError(f"shares must sum to 1 (+/-0.02), got {a.sum():.3f}")
        return v


class Prediction(BaseModel):
    zone_id: str | None
    type_id: int
    type_name: str
    description: str
    confidence: float
    probabilities: list[float]
    unusual_profile: bool
    model_version: str
    disclaimer: str


class DriftRequest(BaseModel):
    profiles: list[Profile] = Field(..., min_length=30, description="recent profiles (>= 30 zones)")


@app.get("/health")
def health():
    try:
        m = get_model()
        return {"status": "ok", "model_loaded": True, "n_types": m.k, "model_version": m.version}
    except Exception as exc:  # model file missing or corrupt
        raise HTTPException(status_code=503, detail=f"model not loaded: {exc}") from exc


@app.post("/predict", response_model=Prediction)
def predict(p: Profile):
    try:
        res = get_model().predict(p.weekday_shares, p.weekend_shares)
    except ProfileError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    res.pop("distance", None)
    return Prediction(zone_id=p.zone_id, **res)


@app.post("/drift/check")
def drift_check(req: DriftRequest):
    """PSI + KS comparison of recent profiles against the training reference."""
    m = get_model()
    cur = np.vstack([validate_profile(p.weekday_shares, p.weekend_shares) for p in req.profiles])
    return drift_report(m.reference_profiles, cur)
