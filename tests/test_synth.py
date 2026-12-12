import numpy as np

from almaty.synth import CityConfig, apply_bus_lane, generate_city


def test_generator_is_deterministic():
    a = generate_city(CityConfig(seed=3, nx=6, ny=5, n_days=28))
    b = generate_city(CityConfig(seed=3, nx=6, ny=5, n_days=28))
    assert np.array_equal(a.counts, b.counts)
    assert a.zones.equals(b.zones)


def test_shapes_and_counts_are_valid(city):
    assert city.counts.shape == (city.n_zones, city.n_days, 24)
    assert city.counts.min() >= 0
    assert city.zones["income_tercile"].isin([0, 1, 2]).all()
    assert abs(city.zones["income_tercile"].value_counts(normalize=True).max() - 1 / 3) < 0.1


def test_rare_days_exist_and_do_not_overlap(city):
    d = city.days
    assert d["is_snow"].sum() > 0 and d["is_holiday"].sum() > 0
    assert (d["is_snow"] & d["is_holiday"]).sum() == 0


def test_poorer_zones_are_observed_less():
    c = generate_city(CityConfig(seed=1, penetration_gap=0.6))
    per_zone = c.counts.sum((1, 2)) / c.lam.sum((1, 2))
    low = c.zones["income_tercile"] == 0
    assert c.lam[low.to_numpy()].sum() / low.sum() < c.lam[~low.to_numpy()].sum() / (~low).sum()
    assert np.isfinite(per_zone).all()


def test_bus_lane_only_thins_peak_hours_of_affected_zones(city):
    zs = [0, 1, 2]
    after = apply_bus_lane(city, zs, start_day=10, effect=0.5, seed=0)
    assert after.sum() < city.counts.sum()
    off_peak = [h for h in range(24) if h not in (7, 8, 9, 17, 18, 19)]
    assert np.array_equal(after[:, :, off_peak], city.counts[:, :, off_peak])
    assert np.array_equal(after[3:], city.counts[3:])
    assert np.array_equal(after[:, :10], city.counts[:, :10])
