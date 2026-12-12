"""Stage 4: drift simulation ("a new bus lane opens") with PSI and KS monitoring."""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from almaty.config import BASE_SEED, MODELS  # noqa: E402
from almaty.drift import FEATURES, PSI_ALERT, drift_report  # noqa: E402
from almaty.features import zone_profiles  # noqa: E402
from almaty.serving import MobilityClassifier  # noqa: E402
from almaty.synth import CityConfig, apply_bus_lane, generate_city  # noqa: E402
from almaty.utils import get_plt, save_json, savefig  # noqa: E402

plt = get_plt()
REF = slice(0, 56)             # 8 weeks before the lane opens
LANE_START = 56
N_NULL = 200
N_REP = 30
FRACTIONS = (0.05, 0.10, 0.20, 0.40)
EFFECTS = (0.15, 0.30, 0.50)
WEEKS = (1, 2, 4, 8)


def corridor(city, frac):
    """Zones closest to an east-west bus corridor from (2, 7.5) km to (16, 5.5) km."""
    a, b = np.array([2.0, 7.5]), np.array([16.0, 5.5])
    pts = city.zones[["x_km", "y_km"]].to_numpy()
    t = np.clip(((pts - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    d = np.linalg.norm(pts - (a + t[:, None] * (b - a)), axis=1)
    return np.argsort(d)[:max(1, int(round(frac * len(pts))))]


def main():
    city = generate_city(CityConfig(seed=BASE_SEED))
    days = city.days
    clf = MobilityClassifier.load(MODELS / "mobility_clusters.joblib")

    def renoise(seed):
        return np.random.default_rng(seed).poisson(city.lam).astype(np.int32)

    def profiles(counts, sl):
        return zone_profiles(counts, days, sl)

    out = {"reference_days": [0, 56], "lane_opens_day": LANE_START, "n_null": N_NULL, "n_rep": N_REP,
           "psi_alert": PSI_ALERT, "ks_alpha": 0.01, "features": FEATURES}

    def null_run(weeks, n, seed0):
        recs = []
        for r in range(n):
            ref = profiles(renoise(seed0 + 2 * r), REF)
            cur = profiles(renoise(seed0 + 2 * r + 1), slice(LANE_START, LANE_START + 7 * weeks))
            recs.append(drift_report(ref, cur))
        return recs

    # ---- null (no change): false-alarm rate and calibrated per-feature PSI thresholds (8-week window)
    null8 = null_run(8, N_NULL, 10_000)
    thr = {f: float(np.percentile([r["features"][f]["psi"] for r in null8], 99)) for f in FEATURES}
    out["null_8w"] = {
        "false_alarm_rate_fixed_rule": float(np.mean([r["alert"] for r in null8])),
        "psi_p99_by_feature": thr,
        "max_psi_mean": float(np.mean([r["max_psi"] for r in null8])),
    }

    def calibrated_alert(rep):
        return any(rep["features"][f]["psi"] > thr[f] or rep["features"][f]["alert_ks"] for f in FEATURES)

    out["null_8w"]["false_alarm_rate_calibrated"] = float(np.mean([calibrated_alert(r) for r in null8]))

    # ---- scenarios
    grid = {}
    example = None
    for frac in FRACTIONS:
        zs = corridor(city, frac)
        for eff in EFFECTS:
            fixed, calib, maxpsi, reassign_aff, reassign_other = [], [], [], [], []
            feat_psi = {f: [] for f in FEATURES}
            for r in range(N_REP):
                seed = 50_000 + 1000 * r + int(frac * 100) + int(eff * 100)
                ref_counts = renoise(seed)
                cur_city = dataclasses.replace(city, counts=renoise(seed + 1))
                cur_counts = apply_bus_lane(cur_city, zs, LANE_START, eff, seed)
                P_ref, P_cur = profiles(ref_counts, REF), profiles(cur_counts, slice(70, 126))
                rep = drift_report(P_ref, P_cur)
                fixed.append(rep["alert"]); calib.append(calibrated_alert(rep)); maxpsi.append(rep["max_psi"])
                for f in FEATURES:
                    feat_psi[f].append(rep["features"][f]["psi"])
                changed = clf.predict_matrix(P_cur) != clf.predict_matrix(P_ref)
                mask = np.zeros(city.n_zones, bool); mask[zs] = True
                reassign_aff.append(changed[mask].mean()); reassign_other.append(changed[~mask].mean())
            grid[f"{frac}|{eff}"] = {
                "fraction": frac, "effect": eff, "n_zones": int(len(zs)),
                "detect_fixed_rule": float(np.mean(fixed)), "detect_calibrated": float(np.mean(calib)),
                "max_psi_mean": float(np.mean(maxpsi)),
                "type_change_rate_affected": float(np.mean(reassign_aff)),
                "type_change_rate_unaffected": float(np.mean(reassign_other)),
                "psi_by_feature": {f: float(np.mean(v)) for f, v in feat_psi.items()}}
            if frac == 0.20 and eff == 0.30:
                example = grid[f"{frac}|{eff}"]
    out["grid"] = grid
    out["example_20pct_30effect"] = example

    # ---- how fast is the lane detected? (20% of zones, effect 0.3); thresholds recalibrated per window
    zs = corridor(city, 0.20)
    lag = {}
    for w in WEEKS:
        null_fit = null_run(w, 100, 90_000 + 1000 * w)           # sets the thresholds
        null_test = null_run(w, 100, 190_000 + 1000 * w)         # independent false-alarm estimate
        thr_w = {f: float(np.percentile([r["features"][f]["psi"] for r in null_fit], 99)) for f in FEATURES}
        alert_w = lambda rep: any(rep["features"][f]["psi"] > thr_w[f] or rep["features"][f]["alert_ks"]  # noqa: E731
                                  for f in FEATURES)
        det = []
        for r in range(N_REP):
            seed = 70_000 + 1000 * r + w
            ref_counts = renoise(seed)
            cur_city = dataclasses.replace(city, counts=renoise(seed + 1))
            cur_counts = apply_bus_lane(cur_city, zs, LANE_START, 0.30, seed)
            rep = drift_report(profiles(ref_counts, REF),
                               profiles(cur_counts, slice(LANE_START, LANE_START + 7 * w)))
            det.append(alert_w(rep))
        lag[str(w)] = {"detection_rate": float(np.mean(det)),
                       "false_alarm_rate": float(np.mean([alert_w(r) for r in null_test])),
                       "psi_threshold_max": max(thr_w.values())}
    out["detection_vs_weeks"] = lag

    # ---- data drift vs "type drift": overall share of zones changing type in the headline scenario
    out["headline"] = {
        "scenario": "20% of zones on the corridor lose 30% of peak-hour demand",
        "detect_rate_calibrated": example["detect_calibrated"],
        "detect_rate_fixed_rule": example["detect_fixed_rule"],
        "affected_zones_changing_type": example["type_change_rate_affected"],
        "unaffected_zones_changing_type": example["type_change_rate_unaffected"],
    }
    save_json(out, "stage4.json")

    # ================= figures =================
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.4))
    for a_, key, title in ((ax[0], "detect_fixed_rule", "Detection: fixed rule (PSI>0.2 or KS)"),
                           (ax[1], "detect_calibrated", "Detection: thresholds calibrated on null")):
        H = np.array([[grid[f"{f}|{e}"][key] for e in EFFECTS] for f in FRACTIONS])
        a_.imshow(H, vmin=0, vmax=1, cmap="viridis", origin="lower")
        a_.set_xticks(range(len(EFFECTS))); a_.set_xticklabels([f"{int(e * 100)}%" for e in EFFECTS])
        a_.set_yticks(range(len(FRACTIONS))); a_.set_yticklabels([f"{int(f * 100)}%" for f in FRACTIONS])
        for i in range(H.shape[0]):
            for j in range(H.shape[1]):
                a_.text(j, i, f"{H[i, j]:.2f}", ha="center", va="center", color="w" if H[i, j] < 0.6 else "k")
        a_.set_xlabel("peak-hour demand reduction"); a_.set_ylabel("zones on the corridor")
        a_.set_title(title, fontsize=9); a_.grid(False)
    ws = list(lag)
    ax[2].plot(ws, [lag[w]["detection_rate"] for w in ws], "o-", color="#2a6fbb", label="detection (lane open)")
    ax[2].plot(ws, [lag[w]["false_alarm_rate"] for w in ws], "s--", color="#b23a48", label="false alarms (no lane)")
    ax[2].set_xlabel("weeks of data after opening"); ax[2].set_ylim(-0.02, 1.02); ax[2].legend(fontsize=7)
    ax[2].set_title("How quickly is the lane noticed? (20%, 30%)", fontsize=9)
    ps = example["psi_by_feature"]
    ax[3].bar(range(len(FEATURES)), [ps[f] for f in FEATURES], color="#d9822b", label="mean PSI in scenario")
    ax[3].plot(range(len(FEATURES)), [thr[f] for f in FEATURES], "k_", ms=18, mew=2, label="null 99th pct")
    ax[3].axhline(PSI_ALERT, color="k", ls="--", lw=1, label="PSI = 0.2")
    ax[3].set_xticks(range(len(FEATURES))); ax[3].set_xticklabels([f.replace("_", "\n") for f in FEATURES], fontsize=7)
    ax[3].set_title("PSI by feature (20% / 30%)", fontsize=9); ax[3].legend(fontsize=6)
    savefig(fig, "stage4_drift.png")

    joblib.dump({"psi_p99": thr}, MODELS / "drift_thresholds.joblib")
    print("null", out["null_8w"])
    print("example", example)
    print("lag", lag)
    for k_, v in grid.items():
        print(k_, v["n_zones"], v["detect_fixed_rule"], v["detect_calibrated"], round(v["max_psi_mean"], 3),
              round(v["type_change_rate_affected"], 3), round(v["type_change_rate_unaffected"], 3))


if __name__ == "__main__":
    main()
