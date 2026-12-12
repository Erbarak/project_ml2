"""Stage 1: EDA, dimensionality reduction, clustering, stability, null model, thesis test."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402

from almaty import clustering as C  # noqa: E402
from almaty.config import BASE_SEED, MODELS, N_BOOT_ARI, SEEDS  # noqa: E402
from almaty.features import name_clusters, summarise_profiles, weekend_ratio, zone_profiles  # noqa: E402
from almaty.serving import fit_bundle  # noqa: E402
from almaty.synth import INFRA_FEATURES, TYPE_NAMES, CityConfig, generate_city  # noqa: E402
from almaty.utils import get_plt, mean_sd, save_json, savefig  # noqa: E402

plt = get_plt()
COLORS = ["#2a6fbb", "#d9822b", "#3a9d5d", "#b23a48", "#7a5ea8", "#555555", "#c2a000", "#0097a7"]


def main():
    city = generate_city(CityConfig(seed=BASE_SEED))
    zones, days = city.zones, city.days
    P = zone_profiles(city.counts, days)
    wr = weekend_ratio(city.counts, days)
    out = {"n_zones": city.n_zones, "n_days": city.n_days, "seed": BASE_SEED}

    # ---------------- EDA ----------------
    out["eda"] = {
        "daily_total_median": float(np.median(city.counts.sum(2).mean(1))),
        "hourly_zero_share": float((city.counts == 0).mean()),
        "daytype_counts": days["daytype"].value_counts().sort_index().to_dict(),
        "true_type_counts": {TYPE_NAMES[k]: int(v) for k, v in
                             zones["true_type"].value_counts().sort_index().items()},
        "income_median_by_tercile": zones.groupby("income_tercile")["income_kkzt"].median().round(0).to_dict(),
        "mean_daily_by_tercile": {int(t): float(city.counts[zones.income_tercile == t].sum(2).mean())
                                  for t in range(3)},
    }

    # ---------------- reduction ----------------
    pca, Z = C.pca_space(P, 0.99)
    out["pca"] = {"n_components": int(pca.n_components_),
                  "explained_variance": float(pca.explained_variance_ratio_.sum()),
                  "pc1_pc2": pca.explained_variance_ratio_[:2].tolist()}
    pca2 = C.PCA(n_components=2).fit(P)
    emb_pca = pca2.transform(P)
    out["embedding_trustworthiness"] = {"pca2": C.embedding_trust(P, emb_pca)}
    tsnes = {}
    for perp in (5, 15, 30, 50):
        e = C.tsne_embed(P, perp, BASE_SEED)
        tsnes[perp] = e
        out["embedding_trustworthiness"][f"tsne_perp{perp}"] = C.embedding_trust(P, e)

    # ---------------- choose k ----------------
    ksel = C.select_k(Z, range(2, 11), BASE_SEED)
    votes = C.consensus_k(ksel)["votes"]
    stab_k = C.stability_curve(Z, range(2, 11), N_BOOT_ARI, BASE_SEED)
    cons = {"votes": votes, **C.choose_k(ksel, stab_k)}
    k = cons["chosen"]
    out["k_selection"] = {"table": ksel.round(4).to_dict(orient="list"), **cons}
    out["stability_by_k"] = stab_k

    # ---------------- final clustering + stability ----------------
    km = C.fit_kmeans(Z, k, BASE_SEED)
    gm = C.fit_gmm(Z, k, BASE_SEED)
    ward = C.fit_ward(Z, k)
    labels = km.labels_
    out["methods_agreement_ari"] = {
        "kmeans_vs_gmm": float(C.adjusted_rand_score(km.labels_, gm.predict(Z))),
        "kmeans_vs_ward": float(C.adjusted_rand_score(km.labels_, ward.labels_)),
    }
    out["silhouette_kmeans"] = float(silhouette_score(Z, labels))
    stab = {}
    for meth in ("kmeans", "gmm"):
        ref = km.labels_ if meth == "kmeans" else gm.predict(Z)
        a = C.bootstrap_ari(Z, ref, k, meth, N_BOOT_ARI, BASE_SEED)
        stab[meth] = {**mean_sd(a), "min": float(a.min())}
    out["stability_ari_20boot"] = stab

    # ---------------- agreement with ground truth (only possible: synthetic) ----------------
    out["vs_true_type"] = C.agreement_with_truth(labels, zones["true_type"])
    out["crosstab_cluster_vs_true"] = pd.crosstab(
        labels, zones["true_type"].map(dict(enumerate(TYPE_NAMES)))).to_dict()

    # ---------------- plain-language profiles ----------------
    summ = summarise_profiles(P, wr)
    summ["cluster"] = labels
    prof_rows = []
    cl_names = name_clusters(summ.drop(columns="cluster"), labels)
    for c in range(k):
        m = summ[summ.cluster == c].drop(columns="cluster").mean()
        name, desc = cl_names[c]
        inc = zones.loc[labels == c, "income_kkzt"]
        prof_rows.append({"cluster": c, "n_zones": int((labels == c).sum()), "name": name,
                          "description": desc, "median_income_kkzt": float(inc.median()),
                          "mean_metro_dist_km": float(zones.loc[labels == c, "metro_dist_km"].mean()),
                          "mean_dist_center_km": float(zones.loc[labels == c, "dist_center_km"].mean()),
                          **{kk: float(v) for kk, v in m.items()}})
    out["cluster_profiles"] = prof_rows
    names = [r["name"] for r in prof_rows]

    # ---------------- the trap: null model ----------------
    out["null_model"] = C.null_experiment(Z, k, n_null=100, seed=BASE_SEED)
    # does the three-criteria consensus also "find" structure in a continuum?
    rng = np.random.default_rng(BASE_SEED)
    cont = C.make_null(Z, "continuum", rng)
    ks_c = C.select_k(cont, range(2, 11), BASE_SEED)
    out["null_k_selection_continuum"] = {"votes": C.consensus_k(ks_c)["votes"],
                                         "max_silhouette": float(ks_c["silhouette"].max())}

    # ---------------- thesis: infrastructure or income? ----------------
    out["thesis"] = C.thesis_test(labels, zones, INFRA_FEATURES, SEEDS, n_boot=1000)

    # ---------------- sensitivity: does the test detect a direct income effect? ----------------
    sens = []
    for eff in (0.0, 0.15, 0.3, 0.5, 0.8):
        d_list, v_list, ari_list = [], [], []
        for s in SEEDS:
            cty = generate_city(CityConfig(seed=s, income_effect=eff))
            Pn = zone_profiles(cty.counts, cty.days)
            _, Zn = C.pca_space(Pn, 0.99)
            ks_n = C.select_k(Zn, range(2, 11), s)
            kk = C.choose_k(ks_n, C.stability_curve(Zn, range(2, 11), 8, s))["chosen"]
            lab = C.fit_kmeans(Zn, kk, s).labels_
            th = C.thesis_test(lab, cty.zones, INFRA_FEATURES, [s], n_boot=200)
            d_list.append(th["delta_income_over_infra"]["mean"])
            v_list.append(th["cramers_v_income_tercile"])
            ari_list.append(C.agreement_with_truth(lab, cty.zones["true_type"])["ari"])
        sens.append({"income_effect": eff, "delta_income_over_infra": mean_sd(d_list),
                     "cramers_v_income": mean_sd(v_list), "ari_vs_true_type": mean_sd(ari_list)})
    out["sensitivity_income_effect"] = sens

    save_json(out, "stage1.json")

    # serving bundle: trained on the reference city (used by the API)
    bundle = fit_bundle(P, wr, labels, BASE_SEED)
    joblib.dump(bundle, MODELS / "mobility_clusters.joblib")
    out["serving_bundle"] = {"k": k, "names": bundle["names"], "temperature": bundle["temperature"],
                             "ood_distance": bundle["ood_distance"]}
    save_json(out, "stage1.json")

    # ================= figures =================
    # 1. k selection
    fig, ax = plt.subplots(1, 4, figsize=(13, 2.8))
    for a, col, title, best in (
            (ax[0], "silhouette", "Silhouette (max)", "max"),
            (ax[1], "davies_bouldin", "Davies-Bouldin (min)", "min"),
            (ax[2], "gmm_bic", "GMM BIC (min)", "min")):
        a.plot(ksel["k"], ksel[col], "o-", color=COLORS[0])
        kb = ksel.loc[ksel[col].idxmax() if best == "max" else ksel[col].idxmin(), "k"]
        a.axvline(kb, color=COLORS[3], ls="--"); a.set_title(f"{title}: k={kb}"); a.set_xlabel("k")
    ax[3].plot(list(out["stability_by_k"]), list(out["stability_by_k"].values()), "o-", color=COLORS[2])
    ax[3].set_title("Bootstrap stability (mean ARI)"); ax[3].set_xlabel("k"); ax[3].set_ylim(0, 1.02)
    savefig(fig, "stage1_k_selection.png")

    # 2. embeddings
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for a, (title, e) in zip(ax, (("PCA (2 components)", emb_pca),
                                  ("t-SNE perplexity 15", tsnes[15]),
                                  ("t-SNE perplexity 50", tsnes[50]))):
        for c in range(k):
            a.scatter(*e[labels == c].T, s=14, color=COLORS[c], label=f"{c}: {names[c]}")
        a.set_title(title); a.set_xticks([]); a.set_yticks([])
    ax[0].legend(fontsize=6.5, loc="best")
    savefig(fig, "stage1_embeddings.png")

    # 3. profiles
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
    for c in range(k):
        ax[0].plot(range(24), P[labels == c, :24].mean(0), color=COLORS[c], label=names[c])
        ax[1].plot(range(24), P[labels == c, 24:].mean(0), color=COLORS[c])
    ax[0].set_title("Weekday: share of daily demand by hour"); ax[1].set_title("Weekend")
    for a in ax:
        a.set_xlabel("hour")
    ax[0].legend(fontsize=7)
    savefig(fig, "stage1_profiles.png")

    # 4. map
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for c in range(k):
        s = labels == c
        ax[0].scatter(zones.x_km[s], zones.y_km[s], color=COLORS[c], s=36, label=names[c])
    ax[0].set_title("Mobility types found by clustering"); ax[0].invert_yaxis(); ax[0].legend(fontsize=6.5)
    sc = ax[1].scatter(zones.x_km, zones.y_km, c=np.log(zones.income_kkzt), cmap="viridis", s=36)
    ax[1].set_title("Median income (log, same zones)"); ax[1].invert_yaxis()
    fig.colorbar(sc, ax=ax[1], shrink=0.8)
    for a in ax:
        a.set_xlabel("east, km")
        a.set_ylabel("south, km")
    savefig(fig, "stage1_map.png")

    # 5. null model
    nm = out["null_model"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    ax[0].hist(nm["gaussian"]["sils"], bins=20, alpha=0.7, color=COLORS[5], label="Gaussian null")
    ax[0].hist(nm["continuum"]["sils"], bins=20, alpha=0.7, color=COLORS[1], label="Continuum null")
    ax[0].axvline(nm["real"]["silhouette"], color=COLORS[3], lw=2, label="real data")
    ax[0].set_xlabel(f"silhouette (k={k})"); ax[0].legend(fontsize=7); ax[0].set_title("Silhouette: real vs structureless")
    ax[1].bar(["real", "Gaussian", "continuum"],
              [nm["real"]["ari"], nm["gaussian"]["ari_mean"], nm["continuum"]["ari_mean"]],
              color=[COLORS[3], COLORS[5], COLORS[1]])
    ax[1].set_ylim(0, 1); ax[1].set_title("Bootstrap stability (mean ARI)")
    savefig(fig, "stage1_null.png")

    # 6. thesis
    th = out["thesis"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    vals = [th["balanced_accuracy"][n]["mean"] for n in ("infra", "income", "both")]
    errs = [th["balanced_accuracy"][n]["sd"] for n in ("infra", "income", "both")]
    ax[0].bar(["infrastructure", "income", "infra + income"], vals, yerr=errs, color=[COLORS[0], COLORS[1], COLORS[2]])
    ax[0].axhline(th["chance"], color="k", ls=":", label="chance"); ax[0].legend(); ax[0].set_ylim(0, 1)
    ax[0].set_title("Predicting a zone's cluster (balanced acc.)")
    ax[1].errorbar([s["income_effect"] for s in sens], [s["delta_income_over_infra"]["mean"] for s in sens],
                   yerr=[s["delta_income_over_infra"]["sd"] for s in sens], fmt="o-", color=COLORS[3], capsize=3)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xlabel("true direct income effect in the generator"); ax[1].set_ylabel("gain from adding income")
    ax[1].set_title("Calibration: the test sees a direct effect when it exists")
    savefig(fig, "stage1_thesis.png")

    print("k =", k, cons, "| silhouette", round(out["silhouette_kmeans"], 3))
    print("stability", stab)
    print("vs truth", out["vs_true_type"])
    print("names", [(r["cluster"], r["name"], r["n_zones"]) for r in prof_rows])
    print("null", {kk: (v if kk == "real" else {a: round(b, 3) for a, b in v.items() if a != "sils"})
                    for kk, v in nm.items()})
    print("thesis", {kk: v for kk, v in th.items()})
    print("sens", [(s["income_effect"], round(s["delta_income_over_infra"]["mean"], 3)) for s in sens])
    print("trust", out["embedding_trustworthiness"])


if __name__ == "__main__":
    main()
