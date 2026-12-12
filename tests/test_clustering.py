import numpy as np

from almaty import clustering as C


def test_bootstrap_ari_is_high_for_well_separated_blobs():
    rng = np.random.default_rng(0)
    Z = np.vstack([rng.normal(0, 0.3, (40, 3)), rng.normal(5, 0.3, (40, 3))])
    lab = C.fit_kmeans(Z, 2, 0).labels_
    assert C.bootstrap_ari(Z, lab, 2, "kmeans", 5, 0).mean() > 0.95


def test_null_models_keep_shape_and_variance():
    Z = np.random.default_rng(1).normal(size=(100, 4)) * [3, 2, 1, 0.5]
    for kind in ("gaussian", "continuum"):
        N = C.make_null(Z, kind, np.random.default_rng(2))
        assert N.shape == Z.shape
        assert np.allclose(N.std(0), Z.std(0), rtol=0.3)


def test_structureless_data_still_gets_a_decent_silhouette():
    """The trap: a Gaussian blob cut in two has a clearly positive silhouette."""
    Z = np.random.default_rng(0).normal(size=(300, 3))
    from sklearn.metrics import silhouette_score
    assert silhouette_score(Z, C.fit_kmeans(Z, 2, 0).labels_) > 0.2


def test_cramers_v_bounds():
    a = np.array([0, 0, 1, 1, 2, 2] * 5)
    assert C.cramers_v(a, a) > 0.99
    assert C.cramers_v(a, np.tile([0, 1], 15)) < 0.2


def test_choose_k_respects_stability_bar():
    import pandas as pd
    df = pd.DataFrame({"k": [2, 3, 4], "gmm_bic": [10, 0, 5]})
    assert C.choose_k(df, {2: 0.95, 3: 0.5, 4: 0.9}, 0.8)["chosen"] == 4
