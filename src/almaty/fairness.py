"""Stage 3: demand forecasting and fairness measurement across income groups."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor

from .synth import INFRA_FEATURES, City
from .utils import ci95

LAG_DAYS = 14          # first usable day (needs 7-day lag and 7-day rolling mean)
TRAIN_END = 100        # days [LAG_DAYS, TRAIN_END) train, [TRAIN_END, end) test
PROXY_FEATURE = "elevation_m"


def build_table(city: City) -> dict:
    """One row per (zone, day, hour); features known one day ahead."""
    Z, D, H = city.counts.shape
    days = np.arange(LAG_DAYS, D)
    zi, di, hi = np.meshgrid(np.arange(Z), days, np.arange(H), indexing="ij")
    zi, di, hi = zi.ravel(), di.ravel(), hi.ravel()
    c = city.counts
    lag7 = c[zi, di - 7, hi]
    cs = np.cumsum(np.concatenate([np.zeros((Z, 1, H)), c], axis=1), axis=1)
    roll7 = (cs[zi, di, hi] - cs[zi, di - 7, hi]) / 7.0
    dd = city.days
    feats = {
        "hour": hi, "dow": dd["dow"].to_numpy()[di],
        "is_holiday": dd["is_holiday"].to_numpy()[di], "is_snow": dd["is_snow"].to_numpy()[di],
        "lag7": lag7, "roll7": roll7,
    }
    for f in INFRA_FEATURES:
        feats[f] = city.zones[f].to_numpy()[zi]
    X = pd.DataFrame(feats)
    return {"X": X, "y": c[zi, di, hi].astype(float), "zone": zi, "day": di, "hour": hi,
            "lam": city.lam[zi, di, hi].astype(float), "is_test": di >= TRAIN_END}


def fit_predict(tab: dict, features: list[str], zone_weight_exp: float = 0.0, seed: int = 0):
    """Poisson gradient boosting; optional zone weights w_z ~ (mean train volume)^-exp."""
    tr, te = ~tab["is_test"], tab["is_test"]
    X, y, zone = tab["X"][features], tab["y"], tab["zone"]
    w = None
    if zone_weight_exp > 0:
        vol = pd.Series(y[tr]).groupby(zone[tr]).mean()
        wz = (vol.to_numpy() ** (-zone_weight_exp))
        wz = wz / wz.mean()
        w = wz[zone[tr]]
    model = HistGradientBoostingRegressor(loss="poisson", max_iter=80, learning_rate=0.1,
                                          max_leaf_nodes=31, random_state=seed)
    model.fit(X[tr], y[tr], sample_weight=w)
    return model.predict(X[te])


def zone_errors(y, yhat, zone, n_zones) -> pd.DataFrame:
    """Per-zone WAPE (sum|e| / sum y), MAE and mean volume on the test period."""
    e = np.abs(y - yhat)
    s_e = np.bincount(zone, weights=e, minlength=n_zones)
    s_y = np.bincount(zone, weights=y, minlength=n_zones)
    n = np.bincount(zone, minlength=n_zones)
    return pd.DataFrame({"wape": s_e / np.maximum(s_y, 1e-9), "mae": s_e / np.maximum(n, 1),
                         "volume": s_y / np.maximum(n, 1)})


def group_metrics(ze: pd.DataFrame, mask_a, mask_b, tau: float = 0.30) -> dict:
    """Metrics for group a (disadvantaged) minus group b (reference)."""
    a, b = ze[mask_a], ze[mask_b]
    return {
        "wape_gap": a["wape"].mean() - b["wape"].mean(),
        "poor_rate_gap": (a["wape"] > tau).mean() - (b["wape"] > tau).mean(),
        "mae_gap": a["mae"].mean() - b["mae"].mean(),
        "wape_a": a["wape"].mean(), "wape_b": b["wape"].mean(),
    }


def bootstrap_group_gap(ze: pd.DataFrame, mask_a, mask_b, tau=0.30, n_boot=2000, seed=0) -> dict:
    """Stratified bootstrap over zones (zones, not hours, are the independent units)."""
    rng = np.random.default_rng(seed)
    ia, ib = np.where(mask_a)[0], np.where(mask_b)[0]
    base = group_metrics(ze, mask_a, mask_b, tau)
    keys = ["wape_gap", "poor_rate_gap", "mae_gap"]
    draws = {k: [] for k in keys}
    W, M = ze["wape"].to_numpy(), ze["mae"].to_numpy()
    for _ in range(n_boot):
        ra, rb = rng.choice(ia, len(ia)), rng.choice(ib, len(ib))
        draws["wape_gap"].append(W[ra].mean() - W[rb].mean())
        draws["poor_rate_gap"].append((W[ra] > tau).mean() - (W[rb] > tau).mean())
        draws["mae_gap"].append(M[ra].mean() - M[rb].mean())
    return {k: {"est": float(base[k]), "ci95": ci95(draws[k])} for k in keys} | {
        "n_a": int(len(ia)), "n_b": int(len(ib)), "wape_a": float(base["wape_a"]),
        "wape_b": float(base["wape_b"])}


def overall_wape(y, yhat) -> float:
    return float(np.abs(y - yhat).sum() / y.sum())


def proxy_scan(zones: pd.DataFrame, features=INFRA_FEATURES) -> pd.DataFrame:
    """Which model inputs encode income?  |Spearman| with log income + AUC for low vs high."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict
    rows = []
    inc = np.log(zones["income_kkzt"])
    sel = zones["income_tercile"].isin([0, 2]).to_numpy()
    y_lh = (zones.loc[sel, "income_tercile"] == 0).astype(int).to_numpy()
    for f in features:
        rho = stats.spearmanr(zones[f], inc)[0]
        Xf = zones.loc[sel, [f]].to_numpy(float)
        Xf = (Xf - Xf.mean(0)) / (Xf.std(0) + 1e-9)
        p = cross_val_predict(LogisticRegression(), Xf, y_lh, cv=5, method="predict_proba")[:, 1]
        rows.append({"feature": f, "spearman_with_income": rho, "abs_spearman": abs(rho),
                     "auc_low_vs_high": roc_auc_score(y_lh, p)})
    return pd.DataFrame(rows).sort_values("abs_spearman", ascending=False)
