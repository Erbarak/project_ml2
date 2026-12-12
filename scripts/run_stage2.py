"""Stage 2: beta-VAE and conditional GAN on daily demand curves (rare days included)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from almaty import gen_metrics as GM  # noqa: E402
from almaty.config import BASE_SEED, MODELS, SEEDS  # noqa: E402
from almaty.features import daily_curves  # noqa: E402
from almaty.generative import BetaVAE, ConditionalGAN, Standardizer  # noqa: E402
from almaty.synth import DAYTYPE_NAMES, CityConfig, generate_city  # noqa: E402
from almaty.utils import get_plt, mean_sd, save_json, savefig  # noqa: E402

plt = get_plt()
BETAS = [0.01, 0.1, 0.5, 1.0, 4.0]
VAE_EPOCHS, GAN_STEPS = 40, 6000
COLORS = ["#2a6fbb", "#d9822b", "#3a9d5d", "#b23a48", "#7a5ea8"]


def split_by_day(days_dt, di, seed):
    """Hold out ~20% of *days* (stratified by day type) so no day is in both sets."""
    rng = np.random.default_rng(seed)
    test_days = []
    for t in range(4):
        ds = np.where(days_dt == t)[0]
        rng.shuffle(ds)
        test_days += ds[:max(1, int(round(0.2 * len(ds))))].tolist()
    return np.isin(di, test_days)


def onehot(a, n):
    out = np.zeros((len(a), n)); out[np.arange(len(a)), a] = 1
    return out


def paired_ci(a, b):
    d = np.asarray(a) - np.asarray(b)
    from scipy import stats
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return {"mean_diff": float(d.mean()), "ci95": [float(d.mean() - h), float(d.mean() + h)]}


def main():
    bundle = joblib.load(MODELS / "mobility_clusters.joblib")
    k = bundle["k"]
    city = generate_city(CityConfig(seed=BASE_SEED))
    X, zi, di, dt = daily_curves(city)
    cl = bundle["reference_labels"][zi]
    C_all = np.hstack([onehot(dt, 4), onehot(cl, k)])
    days_dt = city.days["daytype"].to_numpy()
    out = {"n_samples": int(len(X)), "n_clusters": k,
           "daytype_share": {DAYTYPE_NAMES[t]: float((dt == t).mean()) for t in range(4)}}

    splits = {s: split_by_day(days_dt, di, s) for s in SEEDS}
    scalers, data = {}, {}
    for s in SEEDS:
        te = splits[s]
        sc = Standardizer().fit(X[~te])
        scalers[s] = sc
        data[s] = dict(Xtr=sc.transform(X[~te]), Xte=sc.transform(X[te]), Ctr=C_all[~te],
                       Cte=C_all[te], dttr=dt[~te], dtte=dt[te], cltr=cl[~te], clte=cl[te])
    out["split"] = {"train": int((~splits[SEEDS[0]]).sum()), "test": int(splits[SEEDS[0]].sum()),
                    "test_rare_samples": {DAYTYPE_NAMES[t]: int((data[SEEDS[0]]["dtte"] == t).sum())
                                          for t in range(4)}}

    # ================= A. beta sweep =================
    vaes, sweep = {}, {b: [] for b in BETAS}
    for b in BETAS:
        for s in SEEDS:
            d = data[s]
            v = BetaVAE(24, 64, 8, beta=b, seed=s).fit(d["Xtr"], VAE_EPOCHS)
            ev = v.evaluate(d["Xte"])
            samp = v.sample(2000)
            ev["prior_mmd2"] = GM.mmd2_rbf(samp, d["Xte"], seed=s)
            ev["prior_frechet"] = GM.frechet_distance(samp, d["Xte"])
            sweep[b].append(ev)
            vaes[(b, s)] = v
    out["beta_sweep"] = {str(b): {m: mean_sd([e[m] for e in sweep[b]]) for m in sweep[b][0]}
                         for b in BETAS}
    ok = [b for b in BETAS if out["beta_sweep"][str(b)]["active_dims"]["mean"] >= 2]
    beta_star = min(ok, key=lambda b: out["beta_sweep"][str(b)]["prior_mmd2"]["mean"])
    out["beta_star"] = beta_star
    out["beta_star_rule"] = "lowest prior-sample MMD^2 among betas with >= 2 active latent dims"

    # ================= B. cGAN =================
    gans, g_metrics = {}, []
    cell_rows = []
    for s in SEEDS:
        d = data[s]
        g = ConditionalGAN(24, C_all.shape[1], 8, 64, seed=s).fit(d["Xtr"], d["Ctr"], GAN_STEPS)
        gans[s] = g
        gen_te = g.generate(d["Cte"])                    # same conditions as the real test set
        vae = vaes[(beta_star, s)]
        vae_samp = vae.sample(len(d["Xte"]))
        # floor: a real half vs the other real half
        perm = np.random.default_rng(s).permutation(len(d["Xtr"]))
        half = len(perm) // 2
        ha, hb = d["Xtr"][perm[:half]], d["Xtr"][perm[half:]]
        floor = GM.mmd2_rbf(ha, hb, seed=s)
        m = {
            "cgan_mmd2": GM.mmd2_rbf(gen_te, d["Xte"], seed=s),
            "cgan_frechet": GM.frechet_distance(gen_te, d["Xte"]),
            "vae_mmd2": GM.mmd2_rbf(vae_samp, d["Xte"], seed=s),
            "vae_frechet": GM.frechet_distance(vae_samp, d["Xte"]),
            "real_vs_real_mmd2": floor,
            "real_vs_real_frechet": GM.frechet_distance(ha, hb),
        }
        pr = GM.precision_recall(d["Xte"], gen_te, seed=s)
        m.update({f"cgan_{kk}": vv for kk, vv in pr.items()})
        pr = GM.precision_recall(d["Xte"], vae_samp, seed=s)
        m.update({f"vae_{kk}": vv for kk, vv in pr.items()})
        # ---- mode-collapse test, per (day type x cluster) cell
        rng = np.random.default_rng(s)
        proj = PCA(n_components=4).fit(d["Xtr"])     # signal subspace; 24-d noise would swamp k-NN recall
        for t in range(4):
            for c in range(k):
                real_cell = d["Xte"][(d["dtte"] == t) & (d["clte"] == c)]
                if len(real_cell) < 20:
                    continue
                cond = np.zeros((300, C_all.shape[1])); cond[:, t] = 1; cond[:, 4 + c] = 1
                fake = g.generate(cond)
                tr_cell = d["Xtr"][(d["dttr"] == t) & (d["cltr"] == c)]
                collapsed = tr_cell.mean(0) + rng.normal(0, 0.05, (300, 24))
                ref = tr_cell[rng.choice(len(tr_cell), min(300, len(tr_cell)), replace=False)]
                P_ = lambda A: proj.transform(A)  # noqa: E731
                p = GM.precision_recall(P_(real_cell), P_(fake), k=3, seed=s)
                pc = GM.precision_recall(P_(real_cell), P_(collapsed), k=3, seed=s)
                pr_ = GM.precision_recall(P_(real_cell), P_(ref), k=3, seed=s)
                cell_rows.append({
                    "seed": s, "daytype": DAYTYPE_NAMES[t], "cluster": c, "n_real": int(len(real_cell)),
                    "recall": p["recall"], "precision": p["precision"],
                    "diversity": GM.diversity_ratio(P_(real_cell), P_(fake), seed=s),
                    "real_ref_recall": pr_["recall"],
                    "collapsed_recall": pc["recall"],
                    "collapsed_diversity": GM.diversity_ratio(P_(real_cell), P_(collapsed), seed=s),
                    "mmd2": GM.mmd2_rbf(fake, real_cell, seed=s)})
        # ---- privacy
        pv = GM.nn_privacy(gen_te, d["Xtr"], d["Xte"], seed=s)
        m.update({f"cgan_priv_{kk}": vv for kk, vv in pv.items()})
        pv = GM.nn_privacy(vae_samp, d["Xtr"], d["Xte"], seed=s)
        m.update({f"vae_priv_{kk}": vv for kk, vv in pv.items()})
        g_metrics.append(m)
    out["generation_quality"] = {kk: mean_sd([m[kk] for m in g_metrics]) for kk in g_metrics[0]}

    flag = lambda r: (r["recall"] < 0.5 * r["real_ref_recall"]) or (r["diversity"] < 0.6)  # noqa: E731
    flag_c = lambda r: (r["collapsed_recall"] < 0.5 * r["real_ref_recall"]) or (r["collapsed_diversity"] < 0.6)  # noqa: E731
    out["mode_collapse"] = {
        "rule": ("per (day type x cluster) cell, in the 4-d PCA signal subspace: flagged if recall < 0.5 x "
                 "recall of real training curves (same cell) or diversity ratio < 0.6"),
        "recall_real_reference": mean_sd([np.mean([r["real_ref_recall"] for r in cell_rows if r["seed"] == s]) for s in SEEDS]),
        "n_cells_per_seed": [sum(r["seed"] == s for r in cell_rows) for s in SEEDS],
        "flagged_share_cgan": mean_sd([np.mean([flag(r) for r in cell_rows if r["seed"] == s])
                                       for s in SEEDS]),
        "flagged_share_collapsed_baseline": mean_sd([np.mean([flag_c(r) for r in cell_rows if r["seed"] == s])
                                                     for s in SEEDS]),
        "recall_cgan": mean_sd([np.mean([r["recall"] for r in cell_rows if r["seed"] == s]) for s in SEEDS]),
        "diversity_cgan": mean_sd([np.mean([r["diversity"] for r in cell_rows if r["seed"] == s]) for s in SEEDS]),
        "recall_collapsed": mean_sd([np.mean([r["collapsed_recall"] for r in cell_rows if r["seed"] == s]) for s in SEEDS]),
        "diversity_collapsed": mean_sd([np.mean([r["collapsed_diversity"] for r in cell_rows if r["seed"] == s]) for s in SEEDS]),
        "by_daytype": {DAYTYPE_NAMES[t]: {
            "recall": mean_sd([np.mean([r["recall"] for r in cell_rows if r["seed"] == s and r["daytype"] == DAYTYPE_NAMES[t]]) for s in SEEDS]),
            "diversity": mean_sd([np.mean([r["diversity"] for r in cell_rows if r["seed"] == s and r["daytype"] == DAYTYPE_NAMES[t]]) for s in SEEDS]),
            "mmd2": mean_sd([np.mean([r["mmd2"] for r in cell_rows if r["seed"] == s and r["daytype"] == DAYTYPE_NAMES[t]]) for s in SEEDS]),
        } for t in range(4)},
    }

    # ================= C. train on synthetic, test on real =================
    tstr = {n: {"macro_f1": [], "f1_snow": [], "f1_holiday": []}
            for n in ("real", "synthetic", "synthetic_balanced", "real+synthetic_rare")}
    for s in SEEDS:
        d, g = data[s], gans[s]
        rng = np.random.default_rng(s)
        feat = lambda Xc, Cc: np.hstack([Xc, Cc[:, 4:]])  # noqa: E731  (curve + cluster one-hot)
        # synthetic set with the same condition distribution as real train
        idx = rng.integers(0, len(d["Xtr"]), len(d["Xtr"]))
        S_C = d["Ctr"][idx]
        S_X = g.generate(S_C)
        S_y = S_C[:, :4].argmax(1)
        # balanced synthetic
        n_bal = len(d["Xtr"]) // 4
        Cb = []
        for t in range(4):
            pool = np.where(d["dttr"] == t)[0]
            Cb.append(d["Ctr"][rng.choice(pool, n_bal)])
        Cb = np.vstack(Cb)
        Xb = g.generate(Cb)
        yb = Cb[:, :4].argmax(1)
        # augment rare classes up to the size of the largest class
        counts = np.bincount(d["dttr"], minlength=4)
        aug_C = []
        for t in range(4):
            need = counts.max() - counts[t]
            if need > 0:
                pool = np.where(d["dttr"] == t)[0]
                aug_C.append(d["Ctr"][rng.choice(pool, need)])
        aug_C = np.vstack(aug_C)
        aug_X = g.generate(aug_C)
        sets = {
            "real": (feat(d["Xtr"], d["Ctr"]), d["dttr"]),
            "synthetic": (feat(S_X, S_C), S_y),
            "synthetic_balanced": (feat(Xb, Cb), yb),
            "real+synthetic_rare": (np.vstack([feat(d["Xtr"], d["Ctr"]), feat(aug_X, aug_C)]),
                                    np.r_[d["dttr"], aug_C[:, :4].argmax(1)]),
        }
        for name, (Xs, ys) in sets.items():
            clf = HistGradientBoostingClassifier(max_iter=120, random_state=s).fit(Xs, ys)
            pred = clf.predict(feat(d["Xte"], d["Cte"]))
            f = f1_score(d["dtte"], pred, average=None, labels=[0, 1, 2, 3], zero_division=0)
            tstr[name]["macro_f1"].append(float(f.mean()))
            tstr[name]["f1_holiday"].append(float(f[2]))
            tstr[name]["f1_snow"].append(float(f[3]))
    out["tstr"] = {n: {m: mean_sd(v) for m, v in d.items()} for n, d in tstr.items()}
    out["tstr_paired_diff_vs_real"] = {
        n: {m: paired_ci(tstr[n][m], tstr["real"][m]) for m in ("macro_f1", "f1_holiday", "f1_snow")}
        for n in ("synthetic", "synthetic_balanced", "real+synthetic_rare")}

    save_json(out, "stage2.json")

    # ================= figures =================
    # 1. beta sweep
    fig, ax = plt.subplots(1, 4, figsize=(13, 2.9))
    for a, m, t in zip(ax, ("mse", "kl", "active_dims", "prior_mmd2"),
                       ("held-out reconstruction MSE", "KL (nats/sample)", "active latent dims (of 8)",
                        "prior-sample MMD² (lower = better)")):
        a.errorbar(BETAS, [out["beta_sweep"][str(b)][m]["mean"] for b in BETAS],
                   yerr=[out["beta_sweep"][str(b)][m]["sd"] for b in BETAS], fmt="o-", capsize=3, color=COLORS[0])
        a.set_xscale("log"); a.set_xlabel("beta"); a.set_title(t)
        if m == "prior_mmd2":
            a.axvline(beta_star, color=COLORS[3], ls="--")
    savefig(fig, "stage2_beta_sweep.png")

    # 2. latent space (seed 0)
    s0 = SEEDS[0]; v0 = vaes[(beta_star, s0)]; d0 = data[s0]
    mu, _ = v0.encode(d0["Xte"])
    pc = PCA(2).fit(mu); e = pc.transform(mu)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for t in range(4):
        sel = d0["dtte"] == t
        ax[0].scatter(*e[sel].T, s=4 if t < 2 else 10, alpha=0.5 if t < 2 else 0.9, color=COLORS[t],
                      label=DAYTYPE_NAMES[t])
    ax[0].legend(markerscale=2, fontsize=7); ax[0].set_title(f"VAE latent space (beta={beta_star}) by day type")
    for c in range(k):
        sel = d0["clte"] == c
        ax[1].scatter(*e[sel].T, s=4, alpha=0.5, color=COLORS[c % 5], label=f"cluster {c}")
    ax[1].legend(markerscale=2, fontsize=7); ax[1].set_title("same, by Stage-1 cluster")
    savefig(fig, "stage2_latent.png")

    # 3. interpolation between a commuter weekday and a nightlife weekend curve
    from almaty.features import summarise_profiles, weekend_ratio, zone_profiles
    prof = summarise_profiles(zone_profiles(city.counts, city.days), weekend_ratio(city.counts, city.days))
    prof["c"] = bundle["reference_labels"]
    ca = int(prof.groupby("c")["morning_share"].mean().idxmax())
    cb = int(prof.groupby("c")["night_share"].mean().idxmax())
    ia = np.where((d0["clte"] == ca) & (d0["dtte"] == 0))[0][0]
    ib = np.where((d0["clte"] == cb) & (d0["dtte"] == 1))[0][0]
    ma, mb = mu[ia], mu[ib]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    cmap = plt.get_cmap("viridis")
    for i, a_ in enumerate(np.linspace(0, 1, 9)):
        curve = scalers[s0].inverse(v0.decode(((1 - a_) * ma + a_ * mb)[None, :]))[0]
        ax.plot(range(24), curve, color=cmap(a_), lw=2 if a_ in (0, 1) else 1.2)
    ax.set_xlabel("hour"); ax.set_ylabel("relative demand")
    ax.set_title(f"Latent interpolation: cluster {ca} weekday (purple) → cluster {cb} weekend (yellow)")
    savefig(fig, "stage2_interpolation.png")

    # 4. cGAN samples vs real, rare days
    g0 = gans[s0]
    fig, ax = plt.subplots(2, 4, figsize=(13, 5), sharex=True)
    for r, c in enumerate((ca, cb)):
        for t in range(4):
            real = scalers[s0].inverse(d0["Xte"][(d0["dtte"] == t) & (d0["clte"] == c)])
            cond = np.zeros((300, C_all.shape[1])); cond[:, t] = 1; cond[:, 4 + c] = 1
            fake = scalers[s0].inverse(g0.generate(cond))
            for arr, col, lab in ((real, COLORS[0], "real (test)"), (fake, COLORS[3], "cGAN")):
                if len(arr):
                    ax[r, t].plot(arr.mean(0), color=col, label=lab)
                    ax[r, t].fill_between(range(24), arr.mean(0) - arr.std(0), arr.mean(0) + arr.std(0),
                                          color=col, alpha=0.15)
            ax[r, t].set_title(f"cluster {c} · {DAYTYPE_NAMES[t]}")
    ax[0, 0].legend(fontsize=7)
    savefig(fig, "stage2_gan_samples.png")

    # 5. mode collapse test
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.scatter([r["diversity"] for r in cell_rows], [r["recall"] for r in cell_rows], s=14,
               color=COLORS[3], label="cGAN cells")
    ax.scatter([r["collapsed_diversity"] for r in cell_rows], [r["collapsed_recall"] for r in cell_rows], s=14,
               color="#555555", marker="x", label="deliberately collapsed baseline")
    ax.axvline(0.6, color="k", ls=":"); ax.axhline(0.5, color="k", ls=":")
    ax.set_xlabel("diversity ratio (fake / real)"); ax.set_ylabel("recall (coverage)")
    ax.set_title("Mode-collapse test per (day type × cluster)"); ax.legend(fontsize=7)
    savefig(fig, "stage2_mode_collapse.png")

    # 6. TSTR
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    names = list(tstr)
    w = 0.26
    for j, (m, lab) in enumerate((("macro_f1", "macro-F1"), ("f1_holiday", "F1 holiday"), ("f1_snow", "F1 snow"))):
        ax.bar(np.arange(len(names)) + (j - 1) * w, [out["tstr"][n][m]["mean"] for n in names], w,
               yerr=[out["tstr"][n][m]["sd"] for n in names], label=lab, color=COLORS[j], capsize=2)
    ax.set_xticks(range(len(names))); ax.set_xticklabels([n.replace("+", "\n+") for n in names], fontsize=8)
    ax.set_title("Train on X, test on real hold-out days (mean ± sd, 5 seeds)"); ax.legend(fontsize=7)
    savefig(fig, "stage2_tstr.png")

    q = out["generation_quality"]
    print("beta_star", beta_star)
    for b in BETAS:
        print(" beta", b, {m: round(out["beta_sweep"][str(b)][m]["mean"], 4) for m in out["beta_sweep"][str(b)]})
    print("quality", {kk: round(v["mean"], 4) for kk, v in q.items()})
    print("collapse", {kk: (round(v["mean"], 3) if isinstance(v, dict) and "mean" in v else None)
                       for kk, v in out["mode_collapse"].items() if kk not in ("by_daytype", "rule")})
    print("by_daytype", {t: {m: round(x["mean"], 3) for m, x in v.items()} for t, v in out["mode_collapse"]["by_daytype"].items()})
    print("tstr", {n: {m: round(x["mean"], 3) for m, x in v.items()} for n, v in out["tstr"].items()})
    print("paired", out["tstr_paired_diff_vs_real"])


if __name__ == "__main__":
    main()
