import numpy as np

from almaty.drift import drift_report, psi


def test_psi_is_zero_for_identical_samples():
    x = np.random.default_rng(0).normal(size=500)
    assert psi(x, x) < 1e-9


def test_psi_grows_with_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=1000)
    assert psi(ref, rng.normal(0.2, 1, 1000)) < psi(ref, rng.normal(1.0, 1, 1000))
    assert psi(ref, rng.normal(1.5, 1, 1000)) > 0.2


def test_report_flags_shifted_profiles_but_not_identical(profiles):
    assert not drift_report(profiles, profiles)["alert"]
    shifted = profiles.copy()
    shifted[:, 7:10] *= 2.0                      # morning peak doubles
    shifted[:, :24] /= shifted[:, :24].sum(1, keepdims=True)
    rep = drift_report(profiles, shifted)
    assert rep["alert"] and rep["features"]["morning_share"]["alert_ks"]
