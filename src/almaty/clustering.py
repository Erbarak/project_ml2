"""Stage 1: dimensionality reduction, clustering, k selection, stability, null models."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import (adjusted_rand_score, balanced_accuracy_score,
                             davies_bouldin_score, normalized_mutual_info_score,
                             silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

# ---------------------------------------------------------------- reduction

def pca_space(X: np.ndarray, var: float = 0.99):
    """PCA keeping ``var`` of the variance; returns (model, scores)."""
    pca = PCA(n_components=var, svd_solver="full").fit(X)
    return pca, pca.transform(X)


def tsne_embed(X: np.ndarray, perplexity: float = 20, seed: int = 0) -> np.ndarray:
    return TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed,
                learning_rate="auto").fit_transform(X)


def embedding_trust(X: np.ndarray, emb: np.ndarray, k: int = 10) -> float:
    return float(trustworthiness(X, emb, n_neighbors=k))


# --------------------------------------------------------------- clustering

def fit_kmeans(Z, k, seed=0):
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)


def fit_gmm(Z, k, seed=0):
    return GaussianMixture(n_components=k, covariance_type="diag", n_init=3,
                           reg_covar=1e-6, random_state=seed).fit(Z)


def fit_ward(Z, k):
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit(Z)


def select_k(Z: np.ndarray, ks=range(2, 11), seed: int = 0) -> pd.DataFrame:
    """Three independent criteria: silhouette, Davies-Bouldin (KMeans), BIC (GMM)."""
    rows = []
    for k in ks:
        km = fit_kmeans(Z, k, seed)
        gm = fit_gmm(Z, k, seed)
        rows.append({
            "k": k,
            "silhouette": silhouette_score(Z, km.labels_),
            "davies_bouldin": davies_bouldin_score(Z, km.labels_),
            "gmm_bic": gm.bic(Z),
            "ward_silhouette": silhouette_score(Z, fit_ward(Z, k).labels_),
        })
    df = pd.DataFrame(rows)
    return df


def consensus_k(df: pd.DataFrame) -> dict:
    """Best k per criterion and a consensus (median of the three votes)."""
    votes = {
        "silhouette": int(df.loc[df["silhouette"].idxmax(), "k"]),
        "davies_bouldin": int(df.loc[df["davies_bouldin"].idxmin(), "k"]),
        "gmm_bic": int(df.loc[df["gmm_bic"].idxmin(), "k"]),
    }
    return {"votes": votes, "consensus": int(np.median(list(votes.values())))}


def choose_k(df: pd.DataFrame, stability_by_k: dict, min_stability: float = 0.80) -> dict:
    """Pre-registered rule for the final k.

    1. Take the k with the lowest GMM BIC (the only criterion that trades fit
       against complexity; silhouette and Davies-Bouldin favour the coarsest
       split of any hierarchical data, so they are reported but not used to pick).
    2. Accept it only if its bootstrap stability (mean ARI) is >= ``min_stability``;
       otherwise move to the next-best BIC.
    """
    order = df.sort_values("gmm_bic")["k"].astype(int).tolist()
    for k in order:
        if stability_by_k[int(k)] >= min_stability:
            return {"chosen": int(k), "rule": f"lowest BIC with stability >= {min_stability}",
                    "bic_best": int(order[0])}
    return {"chosen": int(order[0]), "rule": "no k reached the stability bar; using lowest BIC",
            "bic_best": int(order[0])}


def stability_curve(Z, ks, n_boot=20, seed=0) -> dict:
    return {int(k): float(bootstrap_ari(Z, fit_kmeans(Z, k, seed).labels_, k, "kmeans",
                                        n_boot, seed).mean()) for k in ks}


def bootstrap_ari(Z, ref_labels, k, method="kmeans", n_boot=20, seed=0) -> np.ndarray:
    """Stability: refit on a bootstrap resample, relabel *all* zones, compare with ARI."""
    rng = np.random.default_rng(seed)
    out = []
    for b in range(n_boot):
        idx = rng.choice(len(Z), len(Z), replace=True)
        model = fit_kmeans(Z[idx], k, seed + b) if method == "kmeans" else fit_gmm(Z[idx], k, seed + b)
        out.append(adjusted_rand_score(ref_labels, model.predict(Z)))
    return np.array(out)


# --------------------------------------------------------------- null models

def make_null(Z: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Data of the same size and per-component variance, but with no cluster structure.

    gaussian  : independent Gaussian components (one blob).
    continuum : points spread uniformly along the first principal axis (a
                continuum with no gaps) plus Gaussian noise on the other axes.
                This is the case where k-means happily "finds" tidy clusters.
    """
    n, d = Z.shape
    sd = Z.std(0, ddof=1)
    mu = Z.mean(0)
    if kind == "gaussian":
        return mu + rng.normal(size=(n, d)) * sd
    if kind == "continuum":
        out = mu + rng.normal(size=(n, d)) * sd
        half = np.sqrt(3.0) * sd[0]                      # uniform with the same variance
        out[:, 0] = mu[0] + rng.uniform(-half, half, n)
        return out
    raise ValueError(kind)


def null_experiment(Z, k, kinds=("gaussian", "continuum"), n_null=100, seed=0) -> dict:
    """Silhouette and bootstrap-ARI of structureless data vs the real data."""
    rng = np.random.default_rng(seed)
    real_sil = silhouette_score(Z, fit_kmeans(Z, k, seed).labels_)
    ref = fit_kmeans(Z, k, seed).labels_
    real_ari = bootstrap_ari(Z, ref, k, "kmeans", 20, seed).mean()
    res = {"real": {"silhouette": float(real_sil), "ari": float(real_ari)}}
    for kind in kinds:
        sils, aris = [], []
        for i in range(n_null):
            Zn = make_null(Z, kind, rng)
            km = fit_kmeans(Zn, k, seed + i)
            sils.append(silhouette_score(Zn, km.labels_))
            if i < 20:
                aris.append(bootstrap_ari(Zn, km.labels_, k, "kmeans", 10, seed + i).mean())
        sils = np.array(sils)
        res[kind] = {
            "silhouette_mean": float(sils.mean()), "silhouette_sd": float(sils.std(ddof=1)),
            "silhouette_p95": float(np.percentile(sils, 95)),
            "ari_mean": float(np.mean(aris)), "ari_sd": float(np.std(aris, ddof=1)),
            "p_value": float((1 + (sils >= real_sil).sum()) / (1 + n_null)),
            "sils": sils.tolist(),
        }
    return res


# ------------------------------------------------------ thesis: infra vs income

def cramers_v(a, b) -> float:
    tab = pd.crosstab(np.asarray(a), np.asarray(b)).to_numpy()
    chi2 = stats.chi2_contingency(tab, correction=False)[0]
    n = tab.sum()
    r, c = tab.shape
    return float(np.sqrt(chi2 / (n * (min(r, c) - 1))))


def _oof_predict(X, y, seed, n_splits=5):
    """Out-of-fold class predictions of a multinomial logistic regression."""
    pred = np.empty(len(y), dtype=int)
    counts = np.bincount(y)
    n_splits = int(min(n_splits, counts[counts > 0].min()))
    skf = StratifiedKFold(n_splits=max(n_splits, 2), shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
        clf.fit(sc.transform(X[tr]), y[tr])
        pred[te] = clf.predict(sc.transform(X[te]))
    return pred


def thesis_test(labels, zones: pd.DataFrame, infra_cols, seeds, n_boot=1000) -> dict:
    """How well do infrastructure vs income explain which cluster a zone is in?

    Balanced accuracy of cluster prediction from (a) infrastructure only,
    (b) income only, (c) both.  The key quantity is the *increment* from adding
    income to infrastructure, with a bootstrap 95% CI over zones.
    """
    from .utils import ci95
    y = np.asarray(labels)
    X_inf = zones[infra_cols].to_numpy(float)
    X_inc = np.log(zones[["income_kkzt"]].to_numpy(float))
    X_both = np.hstack([X_inf, X_inc])
    preds = {n: [] for n in ("infra", "income", "both")}
    for s in seeds:
        preds["infra"].append(_oof_predict(X_inf, y, s))
        preds["income"].append(_oof_predict(X_inc, y, s))
        preds["both"].append(_oof_predict(X_both, y, s))
    ba = {n: [balanced_accuracy_score(y, p) for p in ps] for n, ps in preds.items()}

    rng = np.random.default_rng(0)
    deltas, gap = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        b = {n: np.mean([balanced_accuracy_score(y[idx], p[idx]) for p in ps])
             for n, ps in preds.items()}
        deltas.append(b["both"] - b["infra"])
        gap.append(b["infra"] - b["income"])
    chance = 1.0 / len(np.unique(y))
    return {
        "balanced_accuracy": {n: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
                              for n, v in ba.items()},
        "chance": chance,
        "delta_income_over_infra": {"mean": float(np.mean(deltas)), "ci95": ci95(deltas)},
        "gap_infra_over_income": {"mean": float(np.mean(gap)), "ci95": ci95(gap)},
        "cramers_v_income_tercile": cramers_v(y, zones["income_tercile"]),
        "cramers_v_peripheral": cramers_v(y, zones["peripheral"]),
    }


def agreement_with_truth(labels, true_labels) -> dict:
    return {"ari": float(adjusted_rand_score(true_labels, labels)),
            "nmi": float(normalized_mutual_info_score(true_labels, labels))}
