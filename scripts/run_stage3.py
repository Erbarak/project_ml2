"""Stage 3: is demand predicted worse in low-income zones?  Measure, explain, mitigate."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from almaty import fairness as F  # noqa: E402
from almaty.config import BASE_SEED, N_BOOT_CI, SEEDS  # noqa: E402
from almaty.synth import INFRA_FEATURES, CityConfig, generate_city  # noqa: E402
from almaty.utils import get_plt, mean_sd, save_json, savefig  # noqa: E402

plt = get_plt()
LAMBDAS = [0.25, 0.5, 0.75, 1.0, 1.5]
TAU = 0.30
COLORS = ["#2a6fbb", "#d9822b", "#3a9d5d", "#b23a48", "#7a5ea8"]


def main():
    out = {"tau": TAU, "train_days": [F.LAG_DAYS, F.TRAIN_END], "lambdas": LAMBDAS,
           "model": "HistGradientBoosting (Poisson loss), day-ahead hourly demand per zone"}
    per_seed = []
    feats_all = ["hour", "dow", "is_holiday", "is_snow", "lag7", "roll7"] + INFRA_FEATURES
    feats_noproxy = [f for f in feats_all if f != F.PROXY_FEATURE]
    configs = [("base", feats_all, 0.0), ("no_proxy", feats_noproxy, 0.0)] + \
              [(f"reweight_{lam}", feats_all, lam) for lam in LAMBDAS]

    for s in SEEDS:
        city = generate_city(CityConfig(seed=s))
        z = city.zones
        tab = F.build_table(city)
        te = tab["is_test"]
        y, zone = tab["y"][te], tab["zone"][te]
        low, high = (z["income_tercile"] == 0).to_numpy(), (z["income_tercile"] == 2).to_numpy()
        inter_a = low & (z["peripheral"] == 1).to_numpy()
        inter_b = high & (z["peripheral"] == 0).to_numpy()
        rec = {"seed": s, "configs": {}}
        # oracle: predicts the true expected demand => irreducible Poisson noise floor
        ze_or = F.zone_errors(y, tab["lam"][te], zone, city.n_zones)
        rec["oracle"] = {"gap": F.group_metrics(ze_or, low, high, TAU),
                         "overall_wape": F.overall_wape(y, tab["lam"][te]),
                         "wape_by_tercile": [float(ze_or.loc[(z["income_tercile"] == t).to_numpy(), "wape"].mean())
                                             for t in range(3)]}
        for name, feats, lam in configs:
            yhat = F.fit_predict(tab, feats, lam, seed=s)
            ze = F.zone_errors(y, yhat, zone, city.n_zones)
            ci = F.bootstrap_group_gap(ze, low, high, TAU, N_BOOT_CI, s)
            inter = F.bootstrap_group_gap(ze, inter_a, inter_b, TAU, N_BOOT_CI, s)
            rec["configs"][name] = {
                "overall_wape": F.overall_wape(y, yhat),
                "wape_by_tercile": [float(ze.loc[(z["income_tercile"] == t).to_numpy(), "wape"].mean())
                                    for t in range(3)],
                "gap_low_vs_high": ci, "intersectional_lowperiph_vs_highcentral": inter,
                "mean_volume_by_tercile": [float(ze.loc[(z["income_tercile"] == t).to_numpy(), "volume"].mean())
                                           for t in range(3)],
            }
            if name == "base" and s == BASE_SEED:
                # sensitivity of the poor-forecast metric to its threshold
                out["tau_sensitivity"] = {str(t): F.bootstrap_group_gap(ze, low, high, t, 1000, s)["poor_rate_gap"]
                                          for t in (0.2, 0.3, 0.4, 0.5)}
                out["wape_by_zone_base_seed42"] = {"wape": ze["wape"].tolist(),
                                                   "tercile": z["income_tercile"].tolist()}
        if s == BASE_SEED:
            out["proxy_scan"] = F.proxy_scan(z).round(4).to_dict(orient="records")
        per_seed.append(rec)
        print("seed", s, "base gap", round(rec["configs"]["base"]["gap_low_vs_high"]["wape_gap"]["est"], 4),
              "oracle gap", round(rec["oracle"]["gap"]["wape_gap"], 4), flush=True)

    out["per_seed"] = per_seed
    agg = {}
    for name, _, _ in configs:
        g = [r["configs"][name] for r in per_seed]
        agg[name] = {
            "overall_wape": mean_sd([x["overall_wape"] for x in g]),
            "wape_gap": mean_sd([x["gap_low_vs_high"]["wape_gap"]["est"] for x in g]),
            "poor_rate_gap": mean_sd([x["gap_low_vs_high"]["poor_rate_gap"]["est"] for x in g]),
            "mae_gap": mean_sd([x["gap_low_vs_high"]["mae_gap"]["est"] for x in g]),
            "inter_wape_gap": mean_sd([x["intersectional_lowperiph_vs_highcentral"]["wape_gap"]["est"] for x in g]),
            "ci_includes_zero_wape_gap": [bool(x["gap_low_vs_high"]["wape_gap"]["ci95"][0] <= 0
                                               <= x["gap_low_vs_high"]["wape_gap"]["ci95"][1]) for x in g],
        }
    agg["oracle"] = {"overall_wape": mean_sd([r["oracle"]["overall_wape"] for r in per_seed]),
                     "wape_gap": mean_sd([r["oracle"]["gap"]["wape_gap"] for r in per_seed])}
    out["aggregate"] = agg
    # paired effect of dropping the proxy and of the reweighting, across the 5 cities
    from almaty.utils import ci95  # noqa: F401
    from scipy import stats

    def paired(a, b):
        d = np.array(a) - np.array(b)
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        return {"mean_diff": float(d.mean()), "ci95": [float(d.mean() - h), float(d.mean() + h)]}
    base_gap = [r["configs"]["base"]["gap_low_vs_high"]["wape_gap"]["est"] for r in per_seed]
    base_wape = [r["configs"]["base"]["overall_wape"] for r in per_seed]
    out["paired_vs_base"] = {}
    for name in ("no_proxy", *[f"reweight_{lam}" for lam in LAMBDAS]):
        out["paired_vs_base"][name] = {
            "wape_gap": paired([r["configs"][name]["gap_low_vs_high"]["wape_gap"]["est"] for r in per_seed], base_gap),
            "overall_wape": paired([r["configs"][name]["overall_wape"] for r in per_seed], base_wape)}
    out["reducible_share_of_gap"] = {
        "model_gap": agg["base"]["wape_gap"], "oracle_gap": agg["oracle"]["wape_gap"],
        "excess_over_oracle": mean_sd([b - r["oracle"]["gap"]["wape_gap"] for b, r in zip(base_gap, per_seed)])}
    save_json(out, "stage3.json")

    # ============ figures ============
    p42 = next(r for r in per_seed if r["seed"] == BASE_SEED)
    base = p42["configs"]["base"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    lbl = ["low", "middle", "high"]
    ax[0].bar(np.arange(3) - 0.2, base["wape_by_tercile"], 0.4, color=COLORS[0], label="gradient boosting")
    ax[0].bar(np.arange(3) + 0.2, p42["oracle"]["wape_by_tercile"], 0.4, color="#999999", label="oracle (true rate)")
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels([f"{t}\nincome" for t in lbl]); ax[0].legend(fontsize=7)
    ax[0].set_title("Forecast error (WAPE) by income tercile"); ax[0].set_ylabel("WAPE")
    items = [("WAPE gap", base["gap_low_vs_high"]["wape_gap"]), ("poor-forecast\nrate gap", base["gap_low_vs_high"]["poor_rate_gap"]),
             ("WAPE gap\nlow·periph vs\nhigh·central", base["intersectional_lowperiph_vs_highcentral"]["wape_gap"])]
    for i, (n, v) in enumerate(items):
        ax[1].errorbar(i, v["est"], yerr=[[v["est"] - v["ci95"][0]], [v["ci95"][1] - v["est"]]], fmt="o", color=COLORS[3], capsize=4)
    ax[1].axhline(0, color="k", lw=0.8); ax[1].set_xticks(range(3)); ax[1].set_xticklabels([n for n, _ in items], fontsize=7)
    ax[1].set_title("Gaps (low − high income) with 95% bootstrap CI")
    ps = out["proxy_scan"]
    ax[2].barh([r["feature"] for r in ps][::-1], [r["abs_spearman"] for r in ps][::-1], color=COLORS[1])
    ax[2].set_title("Proxy scan: |Spearman| with income"); ax[2].set_xlabel("|rho|")
    savefig(fig, "stage3_gap.png")

    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    names = [f"reweight_{lam}" for lam in LAMBDAS]
    dx = [pv_["overall_wape"]["mean_diff"] for pv_ in (out["paired_vs_base"][n] for n in names)]
    dy = [pv_["wape_gap"]["mean_diff"] for pv_ in (out["paired_vs_base"][n] for n in names)]
    ex = [[x_ - out["paired_vs_base"][n]["overall_wape"]["ci95"][0] for x_, n in zip(dx, names)],
          [out["paired_vs_base"][n]["overall_wape"]["ci95"][1] - x_ for x_, n in zip(dx, names)]]
    ey = [[y_ - out["paired_vs_base"][n]["wape_gap"]["ci95"][0] for y_, n in zip(dy, names)],
          [out["paired_vs_base"][n]["wape_gap"]["ci95"][1] - y_ for y_, n in zip(dy, names)]]
    ax.errorbar([0] + dx, [0] + dy, xerr=[[0] + ex[0], [0] + ex[1]], yerr=[[0] + ey[0], [0] + ey[1]],
                fmt="o-", color=COLORS[0], capsize=3)
    for n, x_, y_ in zip(["no re-weighting"] + [f"λ={lam}" for lam in LAMBDAS], [0] + dx, [0] + dy):
        ax.annotate(n, (x_, y_), textcoords="offset points", xytext=(5, 6), fontsize=7)
    ax.axhline(0, color="k", lw=0.6); ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("change in overall WAPE vs. no re-weighting (accuracy cost →)")
    ax.set_ylabel("change in WAPE gap low − high (fairness gain ↓)")
    ax.set_title("Accuracy-vs-fairness trade-off (paired over 5 cities, 95% CI)")
    savefig(fig, "stage3_tradeoff.png")

    b = agg["base"]
    print("base", {k: (round(v["mean"], 4), round(v["sd"], 4)) for k, v in b.items() if isinstance(v, dict)})
    print("oracle", agg["oracle"]["wape_gap"], agg["oracle"]["overall_wape"])
    print("per-terc seed42", base["wape_by_tercile"], p42["oracle"]["wape_by_tercile"], base["mean_volume_by_tercile"])
    print("ci42", base["gap_low_vs_high"])
    print("inter42", base["intersectional_lowperiph_vs_highcentral"])
    for n in names + ["no_proxy"]:
        print(n, round(agg[n]["overall_wape"]["mean"], 4), round(agg[n]["wape_gap"]["mean"], 4), out["paired_vs_base"].get(n, {}).get("wape_gap"))
    print("proxy", [(r["feature"], round(r["spearman_with_income"], 2), round(r["auc_low_vs_high"], 2)) for r in ps[:4]])
    print("tau", out["tau_sensitivity"])


if __name__ == "__main__":
    main()
