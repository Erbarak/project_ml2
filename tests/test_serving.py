import numpy as np
import pytest

from almaty.serving import ProfileError, validate_profile


def test_prediction_is_a_proper_distribution(classifier, valid_profile):
    res = classifier.predict(*valid_profile)
    assert abs(sum(res["probabilities"]) - 1) < 1e-9
    assert 0 <= res["type_id"] < classifier.k
    assert res["probabilities"][res["type_id"]] == pytest.approx(res["confidence"])
    assert "SYNTHETIC" in res["disclaimer"]


def test_centroid_is_assigned_to_its_own_type(classifier):
    for i, c in enumerate(classifier.centroids):
        assert classifier.predict(c[:24], c[24:])["type_id"] == i


@pytest.mark.parametrize("bad", [
    ([0.1] * 23, [1 / 24] * 24),                      # wrong length
    ([1 / 24] * 24, [-0.1] + [1 / 23] * 23),          # negative share
    ([0.5] * 24, [1 / 24] * 24),                      # does not sum to one
    ([float("nan")] * 24, [1 / 24] * 24),             # NaN
])
def test_invalid_profiles_are_rejected(bad):
    with pytest.raises(ProfileError):
        validate_profile(*bad)


def test_far_away_profile_is_flagged_unusual(classifier):
    spike = np.zeros(24); spike[3] = 1.0              # all demand at 03:00
    assert classifier.predict(spike, spike)["unusual_profile"] is True


def test_config_import_survives_read_only_filesystem(monkeypatch):
    """The API container runs as a non-root user: importing the package must not need write access."""
    import importlib
    import pathlib

    import almaty.config as cfg

    def deny(self, *args, **kwargs):
        raise PermissionError("read-only filesystem")

    monkeypatch.setattr(pathlib.Path, "mkdir", deny)
    importlib.reload(cfg)  # must not raise
    assert cfg.MODELS.name == "models"
