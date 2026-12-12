"""Model serving logic, independent of the web framework (so it is easy to test)."""
from __future__ import annotations

import math
import os
from pathlib import Path

import joblib
import numpy as np
from sklearn.cluster import KMeans

from .config import MODELS

MODEL_VERSION = "1.0.0"
DISCLAIMER = ("Decision support for city planners on a SYNTHETIC city. Not for individual-level "
              "decisions. Check the model card before use.")
SHARE_TOLERANCE = 0.02


class ProfileError(ValueError):
    """Raised when an input profile is not a valid pair of 24-hour share vectors."""


def validate_profile(weekday, weekend) -> np.ndarray:
    """Return the 48-vector [weekday | weekend] or raise ``ProfileError``."""
    parts = []
    for name, v in (("weekday_shares", weekday), ("weekend_shares", weekend)):
        a = np.asarray(v, dtype=float)
        if a.shape != (24,):
            raise ProfileError(f"{name} must have exactly 24 values, got shape {a.shape}")
        if not np.isfinite(a).all():
            raise ProfileError(f"{name} contains NaN or infinity")
        if (a < 0).any() or (a > 1).any():
            raise ProfileError(f"{name} values must lie in [0, 1]")
        if abs(a.sum() - 1.0) > SHARE_TOLERANCE:
            raise ProfileError(f"{name} must sum to 1 (+/-{SHARE_TOLERANCE}), got {a.sum():.3f}")
        parts.append(a / a.sum())
    return np.concatenate(parts)


def fit_bundle(P: np.ndarray, wk_ratio: np.ndarray, labels: np.ndarray, seed: int) -> dict:
    """Serving model = centroids (in the raw 48-d profile space) of the given partition."""
    from .features import name_clusters, summarise_profiles
    labels = np.asarray(labels)
    ids = np.unique(labels)
    centroids = np.vstack([P[labels == c].mean(0) for c in ids])
    summ = summarise_profiles(P, wk_ratio)
    names = name_clusters(summ, labels)
    d = np.linalg.norm(P - centroids[np.searchsorted(ids, labels)], axis=1)
    return {"centroids": centroids, "names": [n for n, _ in names],
            "descriptions": [t for _, t in names], "k": len(ids),
            "reference_profiles": P, "reference_labels": labels, "seed": seed,
            "temperature": float(np.median(d)), "ood_distance": float(np.percentile(d, 95)),
            "version": MODEL_VERSION}


def fit_bundle_kmeans(P: np.ndarray, wk_ratio: np.ndarray, k: int, seed: int) -> dict:
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(P).labels_
    return fit_bundle(P, wk_ratio, labels, seed)


class MobilityClassifier:
    """Assigns a zone's demand profile to one of the discovered mobility types."""

    def __init__(self, bundle: dict):
        self.centroids = np.asarray(bundle["centroids"], float)
        self.names = list(bundle["names"])
        self.descriptions = list(bundle["descriptions"])
        self.k = len(self.names)
        ref = np.asarray(bundle["reference_profiles"], float)
        lab = np.asarray(bundle["reference_labels"])
        d = np.linalg.norm(ref - self.centroids[lab], axis=1)
        self.temperature = float(bundle.get("temperature", np.median(d)))
        self.ood_distance = float(bundle.get("ood_distance", np.percentile(d, 95)))
        self.version = bundle.get("version", MODEL_VERSION)
        self.reference_profiles = ref

    @classmethod
    def load(cls, path: str | os.PathLike | None = None) -> "MobilityClassifier":
        path = Path(path or os.environ.get("MODEL_PATH", MODELS / "mobility_clusters.joblib"))
        return cls(joblib.load(path))

    def predict_vector(self, v: np.ndarray) -> dict:
        d = np.linalg.norm(self.centroids - v, axis=1)
        logits = -(d ** 2) / (2 * self.temperature ** 2)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        i = int(d.argmin())
        return {"type_id": i, "type_name": self.names[i], "description": self.descriptions[i],
                "confidence": float(p[i]), "probabilities": [float(x) for x in p],
                "distance": float(d[i]), "unusual_profile": bool(d[i] > self.ood_distance),
                "model_version": self.version, "disclaimer": DISCLAIMER}

    def predict(self, weekday, weekend) -> dict:
        return self.predict_vector(validate_profile(weekday, weekend))

    def predict_matrix(self, P: np.ndarray) -> np.ndarray:
        d = np.linalg.norm(P[:, None, :] - self.centroids[None, :, :], axis=2)
        return d.argmin(1)


def safe_float(x: float) -> float:
    return 0.0 if (x is None or math.isnan(x)) else float(x)
