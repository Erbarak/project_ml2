"""Small helpers: JSON dumping of numpy values, mean/std formatting, plots."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import FIGURES, RESULTS


class _Enc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def save_json(obj, name: str) -> Path:
    path = RESULTS / name
    path.write_text(json.dumps(obj, indent=2, cls=_Enc, ensure_ascii=False))
    return path


def load_json(name: str):
    return json.loads((RESULTS / name).read_text())


def mean_sd(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "n": int(len(v))}


def fmt(ms: dict, nd: int = 3) -> str:
    return f"{ms['mean']:.{nd}f} ± {ms['sd']:.{nd}f}"


def ci95(samples) -> list[float]:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return [float(lo), float(hi)]


def get_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "font.size": 9, "axes.titlesize": 10,
    })
    return plt


def savefig(fig, name: str) -> Path:
    path = FIGURES / name
    fig.savefig(path, bbox_inches="tight")
    fig.clf()
    return path
