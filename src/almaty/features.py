"""Feature construction: zone profiles, daily curves, plain-language cluster profiles."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .synth import City, TYPE_NAMES  # noqa: F401


def regular_day_masks(city: City):
    d = city.days
    wk = (d["daytype"] == 0).to_numpy()
    we = (d["daytype"] == 1).to_numpy()
    return wk, we


def zone_profiles(counts: np.ndarray, days: pd.DataFrame, day_slice=None) -> np.ndarray:
    """(Z, 48): normalised weekday + weekend 24 h shares on regular days.

    Normalising removes the zone's volume, so clustering sees *behaviour*
    (shape of the day) and not size.
    """
    if day_slice is not None:
        counts, days = counts[:, day_slice, :], days.iloc[day_slice]
    wk = (days["daytype"] == 0).to_numpy()
    we = (days["daytype"] == 1).to_numpy()
    a = counts[:, wk, :].mean(1)
    b = counts[:, we, :].mean(1)
    a = a / np.maximum(a.sum(1, keepdims=True), 1e-9)
    b = b / np.maximum(b.sum(1, keepdims=True), 1e-9)
    return np.hstack([a, b])


def weekend_ratio(counts: np.ndarray, days: pd.DataFrame) -> np.ndarray:
    wk = (days["daytype"] == 0).to_numpy()
    we = (days["daytype"] == 1).to_numpy()
    return counts[:, we, :].sum(2).mean(1) / np.maximum(counts[:, wk, :].sum(2).mean(1), 1e-9)


def summarise_profiles(P: np.ndarray, wk_ratio: np.ndarray) -> pd.DataFrame:
    """Interpretable per-zone descriptors of a (Z, 48) profile matrix."""
    a, b = P[:, :24], P[:, 24:]
    ent = -(a * np.log(a + 1e-12)).sum(1) / np.log(24)
    return pd.DataFrame({
        "peak_hour_weekday": a.argmax(1),
        "peak_hour_weekend": b.argmax(1),
        "morning_share": a[:, 7:10].sum(1),
        "evening_share": a[:, 17:20].sum(1),
        "midday_share": a[:, 11:15].sum(1),
        "night_share": a[:, [22, 23, 0, 1, 2, 3]].sum(1),
        "early_share": a[:, 4:7].sum(1),
        "flatness": ent,
        "weekend_ratio": wk_ratio,
    })


_PHRASES = {
    "night_share": ("late-night heavy", "quiet at night"),
    "weekend_ratio": ("weekend-driven", "weekday-driven"),
    "flatness": ("flat all day", "sharply peaked"),
    "early_share": ("early-morning start", "late starter"),
    "morning_share": ("strong morning peak", "weak morning peak"),
    "evening_share": ("strong evening peak", "weak evening peak"),
    "midday_share": ("busy at midday", "quiet at midday"),
}


def name_clusters(summ: pd.DataFrame, labels: np.ndarray) -> list[tuple[str, str]]:
    """Plain-language name + description of every cluster, from data only.

    A cluster is described by the two descriptors on which it differs most
    (in zone-level standard deviations) from the average zone.  No ground truth
    is used, so the names are what an analyst would see in a real city.
    """
    cols = list(_PHRASES)
    mu, sd = summ[cols].mean(), summ[cols].std().replace(0, 1)
    out = []
    for c in np.unique(labels):
        m = summ.loc[labels == c, cols + ["peak_hour_weekday", "peak_hour_weekend"]].mean()
        z = ((m[cols] - mu) / sd)
        top = z.abs().sort_values(ascending=False).index[:2]
        phr = [_PHRASES[t][0 if z[t] > 0 else 1] for t in top]
        name = f"C{c}: " + ", ".join(phr)
        desc = (f"{phr[0]} and {phr[1]}; weekday peak ~{int(round(m.peak_hour_weekday))}:00, "
                f"weekend peak ~{int(round(m.peak_hour_weekend))}:00, weekend/weekday volume "
                f"{m.weekend_ratio:.2f}, {m.night_share:.0%} of rides at 22:00-04:00")
        out.append((name, desc))
    return out


def daily_curves(city: City):
    """Relative daily curves for the generative models.

    Each (zone, day) curve is divided by the zone's mean hourly demand on
    regular days, so a value of 1.0 means "a normal hour for this zone".
    Returns X (Z*D, 24), and index arrays zone_idx, day_idx, daytype.
    """
    reg = (city.days["daytype"] <= 1).to_numpy()
    scale = city.counts[:, reg, :].mean(axis=(1, 2))[:, None, None]
    rel = city.counts / np.maximum(scale, 1e-9)
    Z, D, _ = rel.shape
    zi = np.repeat(np.arange(Z), D)
    di = np.tile(np.arange(D), Z)
    return rel.reshape(Z * D, 24).astype(np.float64), zi, di, city.days["daytype"].to_numpy()[di]
