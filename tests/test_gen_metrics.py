import numpy as np

from almaty import gen_metrics as GM


def test_mmd_is_near_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    a, b, c = rng.normal(size=(400, 5)), rng.normal(size=(400, 5)), rng.normal(2, 1, (400, 5))
    assert abs(GM.mmd2_rbf(a, b)) < 0.01 < GM.mmd2_rbf(a, c)


def test_collapsed_generator_is_detected():
    rng = np.random.default_rng(1)
    real = rng.normal(size=(300, 4))
    collapsed = np.zeros((300, 4)) + rng.normal(0, 0.01, (300, 4))
    assert GM.diversity_ratio(real, collapsed) < 0.1
    assert GM.precision_recall(real, collapsed)["recall"] < 0.2


def test_privacy_check_catches_memorisation():
    rng = np.random.default_rng(2)
    train, hold = rng.normal(size=(500, 6)), rng.normal(size=(500, 6))
    assert GM.nn_privacy(train[:200].copy(), train, hold)["exact_copies"] == 1.0
    fresh = GM.nn_privacy(rng.normal(size=(300, 6)), train, hold)
    assert 0.5 < fresh["median_ratio"] < 1.5
