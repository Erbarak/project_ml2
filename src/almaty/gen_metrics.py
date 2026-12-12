"""Quality, mode-collapse and privacy metrics for generated demand curves."""
from __future__ import annotations

import numpy as np
from scipy import linalg
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors


def _sub(X, n, rng):
    return X if len(X) <= n else X[rng.choice(len(X), n, replace=False)]


def mmd2_rbf(X, Y, max_n=1500, seed=0) -> float:
    """Unbiased MMD^2 with an RBF kernel, bandwidth = median pairwise distance."""
    rng = np.random.default_rng(seed)
    X, Y = _sub(X, max_n, rng), _sub(Y, max_n, rng)
    Z = np.vstack([X, Y])
    med = np.median(pairwise_distances(_sub(Z, 600, rng)))
    g = 1.0 / (2 * med ** 2 + 1e-12)
    kxx = np.exp(-g * pairwise_distances(X, X, metric="sqeuclidean"))
    kyy = np.exp(-g * pairwise_distances(Y, Y, metric="sqeuclidean"))
    kxy = np.exp(-g * pairwise_distances(X, Y, metric="sqeuclidean"))
    n, m = len(X), len(Y)
    return float((kxx.sum() - np.trace(kxx)) / (n * (n - 1))
                 + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())


def frechet_distance(X, Y) -> float:
    """Fréchet distance between Gaussians fitted to X and Y (FID without the CNN)."""
    mu1, mu2 = X.mean(0), Y.mean(0)
    s1, s2 = np.cov(X, rowvar=False), np.cov(Y, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def precision_recall(real, fake, k=5, max_n=1500, seed=0) -> dict:
    """k-NN manifold precision / recall (Kynkaanniemi et al., 2019).

    precision: share of fake samples inside the real manifold (quality).
    recall   : share of real samples inside the fake manifold (coverage).
    Low recall with decent precision is the signature of mode collapse.
    """
    rng = np.random.default_rng(seed)
    real, fake = _sub(real, max_n, rng), _sub(fake, max_n, rng)

    def radii(A):
        nn = NearestNeighbors(n_neighbors=k + 1).fit(A)
        return nn.kneighbors(A)[0][:, -1]

    rr, rf = radii(real), radii(fake)
    d_rf = pairwise_distances(real, fake)
    precision = float((d_rf <= rr[:, None]).any(0).mean())
    recall = float((d_rf <= rf[None, :]).any(1).mean())
    return {"precision": precision, "recall": recall}


def diversity_ratio(real, fake, max_n=600, seed=0) -> float:
    """Mean pairwise distance of fake / of real.  << 1 means the generator is collapsing."""
    rng = np.random.default_rng(seed)
    real, fake = _sub(real, max_n, rng), _sub(fake, max_n, rng)
    return float(pairwise_distances(fake).mean() / pairwise_distances(real).mean())


def nn_privacy(synth, train, holdout, seed=0, max_n=3000) -> dict:
    """Nearest-neighbour privacy check.

    d_syn = distance from each synthetic curve to its nearest *training* curve.
    d_ref = same for genuinely new real curves (the hold-out set).
    If the generator memorised the training set, d_syn is much smaller than
    d_ref.  ``too_close`` is the share of synthetic samples closer to a training
    curve than the 5th percentile of d_ref (about 5% is expected by chance).
    """
    rng = np.random.default_rng(seed)
    synth, holdout = _sub(synth, max_n, rng), _sub(holdout, max_n, rng)
    nn = NearestNeighbors(n_neighbors=1).fit(train)
    d_syn = nn.kneighbors(synth)[0][:, 0]
    d_ref = nn.kneighbors(holdout)[0][:, 0]
    thr = np.percentile(d_ref, 5)
    return {"median_ratio": float(np.median(d_syn) / np.median(d_ref)),
            "too_close": float((d_syn < thr).mean()),
            "exact_copies": float((d_syn < 1e-6).mean())}
