import numpy as np
import pytest

from almaty.features import weekend_ratio, zone_profiles
from almaty.serving import MobilityClassifier, fit_bundle_kmeans
from almaty.synth import CityConfig, generate_city


@pytest.fixture(scope="session")
def city():
    return generate_city(CityConfig(seed=7, nx=9, ny=8, n_days=70))


@pytest.fixture(scope="session")
def profiles(city):
    return zone_profiles(city.counts, city.days)


@pytest.fixture(scope="session")
def classifier(city, profiles):
    b = fit_bundle_kmeans(profiles, weekend_ratio(city.counts, city.days), 4, 0)
    return MobilityClassifier(b)


@pytest.fixture()
def valid_profile(profiles):
    return list(profiles[0][:24]), list(profiles[0][24:])


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(0)
