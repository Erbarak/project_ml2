"""EDA figures for the full report, drawn from the exported dataset in data/.

Run:  python scripts/make_eda_figures.py   (after scripts/export_dataset.py)
Writes reports/figures/eda_*.png and reports/results/eda.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from almaty.config import DATA  # noqa: E402
from almaty.utils import get_plt, save_json, savefig  # noqa: E402

plt = get_plt()
DAYTYPES = ["weekday", "weekend", "holiday", "snow"]
DT_COLORS = ["#2a6fbb", "#d9822b", "#3a9d5d", "#b23a48"]
TERC_COLORS = ["#7a5ea8", "#3a9d5d", "#d9a82b"]
TERC_NAMES = ["low income", "middle income", "high income"]


def main():
    zones = pd.read_csv(DATA / "zones.csv")
    days = pd.read_csv(DATA / "days.csv")
    dem = pd.read_csv(DATA / "demand_hourly.csv.gz").merge(days[["day", "daytype"]], on="day")

    # 1. city-wide hourly curve by day type
    curve = dem.groupby(["daytype", "hour"]).trips.mean().unstack(0)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for t in range(4):
        ax.plot(curve.index, curve[t], color=DT_COLORS[t], lw=2, label=f"{DAYTYPES[t]} ({(days.daytype == t).sum()} days)")
    ax.set_xlabel("hour of day")
    ax.set_ylabel("mean trips per zone-hour")
    ax.set_title("Whole city: mean hourly demand by day type")
    ax.set_xticks(range(0, 24, 3))
    ax.legend(fontsize=8)
    savefig(fig, "eda_daytype_curves.png")

    # 2. income versus observed volume (the coverage effect)
    daily = dem.groupby("zone_id").trips.sum() / days.shape[0]
    expected = dem.groupby("zone_id").expected_trips.sum() / days.shape[0]
    z = zones.set_index("zone_id").assign(daily=daily, expected=expected)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw={"width_ratios": [1.6, 1]})
    for t in range(3):
        s = z[z.income_tercile == t]
        ax[0].scatter(s.income_kkzt, s.daily, s=16, color=TERC_COLORS[t], label=TERC_NAMES[t])
    ax[0].set_xscale("log")
    ax[0].set_xlabel("median income, thousand KZT (log scale)")
    ax[0].set_ylabel("observed trips per day")
    ax[0].set_title("Income and observed demand per zone")
    ax[0].legend(fontsize=8)
    data = [z[z.income_tercile == t].daily.values for t in range(3)]
    bp = ax[1].boxplot(data, patch_artist=True, widths=0.55)
    for patch, c in zip(bp["boxes"], TERC_COLORS):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    ax[1].set_xticks([1, 2, 3], ["low", "middle", "high"])
    ax[1].set_xlabel("income tercile")
    ax[1].set_ylabel("observed trips per day")
    ax[1].set_title("Poorer zones record fewer trips")
    savefig(fig, "eda_income_volume.png")

    # 3. hidden ground truth: how many zones of each type, and where income sits
    tt = zones.groupby("true_type_name").agg(n=("zone_id", "size"), income=("income_kkzt", "median"),
                                             metro=("metro_dist_km", "mean"), elev=("elevation_m", "mean"))
    tt = tt.sort_values("n", ascending=False)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.0))
    ax[0].bar(tt.index, tt.n, color="#2a6fbb")
    ax[0].set_title("Hidden true mobility type (evaluation only)")
    ax[0].set_ylabel("zones")
    ax[1].bar(tt.index, tt.income, color="#d9a82b")
    ax[1].set_title("Median income by true type")
    ax[1].set_ylabel("thousand KZT")
    for a in ax:
        a.tick_params(axis="x", labelrotation=20)
    savefig(fig, "eda_true_types.png")

    save_json({
        "n_rows_hourly": int(dem.shape[0]),
        "trips_total": int(dem.trips.sum()),
        "observed_over_expected": float(dem.trips.sum() / dem.expected_trips.sum()),
        "daily_by_tercile": {TERC_NAMES[t]: float(np.median(data[t])) for t in range(3)},
        "peak_weekday_hour": int(curve[0].idxmax()),
        "peak_weekday_value": float(curve[0].max()),
        "true_types": {k: {"n": int(v.n), "median_income": float(v.income), "mean_metro_km": float(v.metro),
                           "mean_elevation_m": float(v.elev)} for k, v in tt.iterrows()},
    }, "eda.json")
    print("EDA figures written")


if __name__ == "__main__":
    main()
