"""Experiment tracking: MLflow when installed, otherwise an append-only JSONL file.

The repository's requirements list MLflow; the JSONL fallback keeps the pipeline
runnable (and testable) in environments where it cannot be installed.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .config import ROOT

LOCAL_LOG = ROOT / "mlruns_local" / "runs.jsonl"


def log_run(name: str, params: dict, metrics: dict, artifacts: list[Path] | None = None) -> str:
    """Log one run; returns the backend used ('mlflow' or 'jsonl')."""
    flat = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
    try:
        import mlflow  # type: ignore
        mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
        mlflow.set_experiment("hidden-districts-of-almaty")
        with mlflow.start_run(run_name=name):
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_metrics(flat)
            for a in artifacts or []:
                mlflow.log_artifact(str(a))
        return "mlflow"
    except ImportError:
        LOCAL_LOG.parent.mkdir(exist_ok=True)
        with LOCAL_LOG.open("a") as fh:
            fh.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "run": name,
                                 "params": params, "metrics": flat}) + "\n")
        return "jsonl"
