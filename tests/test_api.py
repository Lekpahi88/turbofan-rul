from fastapi.testclient import TestClient

from rul import api, baseline
from rul.data import SENSOR_COLS, SETTING_COLS, load_split


def test_predict_endpoint(data_dir, tmp_path, monkeypatch):
    train, test, _ = load_split(data_dir)
    path = tmp_path / "m.joblib"
    baseline.save(baseline.train_baseline(train, "ridge"), path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    api.get_bundle.cache_clear()

    engine = test[test["unit"] == 1]
    body = {
        "unit": 1,
        "cycles": [
            {"cycle": int(r.cycle), "settings": [r[c] for c in SETTING_COLS], "sensors": [r[c] for c in SENSOR_COLS]}
            for _, r in engine.iterrows()
        ],
    }
    client = TestClient(api.app)
    assert client.get("/health").json()["status"] == "ok"
    resp = client.post("/predict", json=body)
    assert resp.status_code == 200
    assert resp.json()["predicted_rul"] >= 0


def test_predict_rejects_bad_input():
    client = TestClient(api.app)
    resp = client.post("/predict", json={"cycles": [{"cycle": 1, "settings": [0, 0], "sensors": []}]})
    assert resp.status_code == 422
