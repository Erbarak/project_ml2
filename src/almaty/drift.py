"""Stage 4 monitoring: PSI and Kolmogorov-Smirnov drift tests on profile features."""
from __future__ import annotations

import numpy as np
from scipy import stats

FEATURES = ["morning_share", "evening_share", "midday_share", "night_share", "early_share", "flatness"]
PSI_ALERT = 0.20          # conventional "significant shift" level
KS_ALPHA = 0.01           # before Bonferroni correction over the monitored features


def monitor_frame(P: np.ndarray) -> dict[str, np.ndarray]:
    """Interpretable summaries of (n, 48) weekday|weekend share profiles."""
    a = P[:, :24]
    ent = -(a * np.log(a + 1e-12)).sum(1) / np.log(24)
    return {
        "morning_share": a[:, 7:10].sum(1), "evening_share": a[:, 17:20].sum(1),
        "midday_share": a[:, 11:15].sum(1), "night_share": a[:, [22, 23, 0, 1, 2, 3]].sum(1),
        "early_share": a[:, 4:7].sum(1), "flatness": ent,
    }


def psi(ref, cur, bins: int = 5, eps: float = 1e-4) -> float:
    """Population Stability Index with quantile bins fixed on the reference sample."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(cur, edges)[0] / len(cur)
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return float(((q - p) * np.log(q / p)).sum())


def drift_report(P_ref: np.ndarray, P_cur: np.ndarray, psi_thr: float = PSI_ALERT,
                 ks_alpha: float = KS_ALPHA) -> dict:
    ref, cur = monitor_frame(P_ref), monitor_frame(P_cur)
    per_feature = {}
    for f in FEATURES:
        ks = stats.ks_2samp(ref[f], cur[f])
        per_feature[f] = {"psi": psi(ref[f], cur[f]), "ks_stat": float(ks.statistic),
                          "ks_p": float(ks.pvalue)}
        per_feature[f]["alert_psi"] = per_feature[f]["psi"] > psi_thr
        per_feature[f]["alert_ks"] = per_feature[f]["ks_p"] < ks_alpha / len(FEATURES)
    return {"features": per_feature,
            "alert": any(v["alert_psi"] or v["alert_ks"] for v in per_feature.values()),
            "max_psi": max(v["psi"] for v in per_feature.values())}
