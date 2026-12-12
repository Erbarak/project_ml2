"""API tests; skipped automatically when FastAPI / httpx are not installed."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def client(monkeypatch, tmp_path, city, profiles):
    import joblib

    from almaty.features import weekend_ratio
    from almaty.serving import fit_bundle_kmeans
    path = tmp_path / "m.joblib"
    joblib.dump(fit_bundle_kmeans(profiles, weekend_ratio(city.counts, city.days), 4, 0), path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    from api import main
    main.get_model.cache_clear()
    return TestClient(main.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_ok(client, valid_profile):
    wd, we = valid_profile
    r = client.post("/predict", json={"zone_id": "z1", "weekday_shares": wd, "weekend_shares": we})
    assert r.status_code == 200 and abs(sum(r.json()["probabilities"]) - 1) < 1e-6


def test_predict_rejects_invalid_input(client):
    r = client.post("/predict", json={"weekday_shares": [0.5] * 24, "weekend_shares": [1 / 24] * 24})
    assert r.status_code == 422
