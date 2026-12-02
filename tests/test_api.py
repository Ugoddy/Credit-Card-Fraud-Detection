from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_risky(risky_txn):
    r = client.post("/predict", json=risky_txn)
    assert r.status_code == 200
    body = r.json()
    assert body["is_fraud_pred"] == 1 and body["risk_level"] == "HIGH"


def test_predict_normal_uses_history_defaults(normal_txn):
    r = client.post("/predict", json=normal_txn)
    assert r.status_code == 200
    assert r.json()["risk_level"] == "LOW"


def test_batch(risky_txn, normal_txn):
    r = client.post("/predict/batch", json={"transactions": [risky_txn, normal_txn]})
    assert r.status_code == 200
    assert r.json()["n_flagged"] == 1


def test_validation_errors(normal_txn):
    assert client.post("/predict", json={**normal_txn, "category": "bitcoin"}).status_code == 422
    assert client.post("/predict", json={**normal_txn, "amt": -5}).status_code == 422
    bad = dict(normal_txn); bad.pop("amt")
    assert client.post("/predict", json=bad).status_code == 422
