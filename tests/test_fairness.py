import numpy as np

from almaty import fairness as F


def test_perfect_forecast_has_zero_error():
    y = np.array([5.0, 6, 7, 8]); zone = np.array([0, 0, 1, 1])
    ze = F.zone_errors(y, y, zone, 2)
    assert (ze["wape"] == 0).all() and (ze["mae"] == 0).all()


def test_group_gap_sign_and_bootstrap_interval_covers_estimate():
    import pandas as pd
    rng = np.random.default_rng(0)
    ze = pd.DataFrame({"wape": np.r_[rng.normal(0.35, 0.03, 40), rng.normal(0.25, 0.03, 40)],
                       "mae": rng.normal(2, 0.1, 80), "volume": np.ones(80)})
    a, b = np.arange(80) < 40, np.arange(80) >= 40
    res = F.bootstrap_group_gap(ze, a, b, 0.30, 500, 0)
    lo, hi = res["wape_gap"]["ci95"]
    assert res["wape_gap"]["est"] > 0.05 and lo <= res["wape_gap"]["est"] <= hi and lo > 0


def test_feature_table_has_no_future_leakage(city):
    tab = F.build_table(city)
    row = 12345
    z, d, h = tab["zone"][row], tab["day"][row], tab["hour"][row]
    assert tab["X"]["lag7"].iloc[row] == city.counts[z, d - 7, h]
    assert tab["X"]["roll7"].iloc[row] == np.mean(city.counts[z, d - 7:d, h])
