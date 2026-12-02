import pandas as pd

from fraud_detection.predict import FraudModel


def test_model_loads_with_valid_config():
    m = FraudModel()
    assert 0 < m.threshold < 1
    assert m.medium < m.threshold
    assert m.config["test_metrics"]["pr_auc"] > 0.5


def test_risky_scores_higher_than_normal(risky_txn, normal_txn):
    m = FraudModel()
    res = m.predict(pd.DataFrame([risky_txn, normal_txn]))
    assert res.loc[0, "fraud_score"] > res.loc[1, "fraud_score"]
    assert res.loc[0, "risk_level"] == "HIGH"
    assert res.loc[1, "risk_level"] == "LOW"
    assert res["fraud_score"].between(0, 1).all()
