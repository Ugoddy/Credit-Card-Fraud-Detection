"""Train, compare and save the fraud model.

Usage
-----
    python -m fraud_detection.train                      # synthetic data (auto-generated)
    python -m fraud_detection.train --data data/transactions.csv
    python -m fraud_detection.train --mlflow             # also log runs to MLflow (view: mlflow ui --backend-store-uri sqlite:///mlflow.db)

Outputs
-------
    models/fraud_pipeline.joblib   - the full sklearn Pipeline (features + model)
    models/fraud_config.json       - threshold, metrics, schema, metadata
    reports/test_scores.csv.gz     - scored hold-out set (feeds the dashboard)
    reports/model_comparison.csv   - all candidate models on validation data
    reports/feature_importance.csv - permutation importance
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline

from .config import (
    CONFIG_PATH, HISTORY_FEATURES, ROOT_DIR, MODEL_INPUT_COLUMNS, MODEL_PATH, MODELS_DIR,
    RANDOM_STATE, RAW_DATA_PATH, REPORTS_DIR, SAMPLE_DATA_PATH, TARGET,
    TEST_SCORES_PATH, TIMESTAMP,
)
from .data import generate_transactions, load_transactions, make_sample, time_based_split
from .features import FraudFeatureBuilder, add_card_history_features, build_preprocessor

FEATURE_INPUTS = MODEL_INPUT_COLUMNS + HISTORY_FEATURES


def candidate_models() -> dict:
    """Models compared in the notebook and here. All handle class imbalance."""
    return {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=2000, C=0.5),
        "random_forest": RandomForestClassifier(
            n_estimators=150, min_samples_leaf=3, class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.08, max_iter=400, max_leaf_nodes=31, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=30,
            class_weight={0: 1, 1: 10}, random_state=RANDOM_STATE),
    }


def make_pipeline(model) -> Pipeline:
    return Pipeline([
        ("features", FraudFeatureBuilder()),
        ("preprocess", build_preprocessor()),
        ("model", model),
    ])


def best_f1_threshold(y_true, scores) -> tuple[float, float]:
    """Threshold on the validation set that maximises F1."""
    p, r, t = precision_recall_curve(y_true, scores)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(t[i]), float(f1[i])


def evaluate(y_true, scores, threshold, amounts=None) -> dict:
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    out = {
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred)), 4),
        "f1": round(float(f1_score(y_true, pred)), 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "alert_rate": round(float(pred.mean()), 5),
    }
    if amounts is not None:
        amounts = np.asarray(amounts)
        fraud_total = amounts[np.asarray(y_true) == 1].sum()
        caught = amounts[(np.asarray(y_true) == 1) & (pred == 1)].sum()
        out["fraud_amount_total"] = round(float(fraud_total), 2)
        out["fraud_amount_caught"] = round(float(caught), 2)
        out["fraud_amount_caught_pct"] = round(float(caught / fraud_total), 4) if fraud_total else 0.0
    return out


def get_data(path) -> tuple[pd.DataFrame, str]:
    if path is None:
        path = RAW_DATA_PATH
    if not path.exists():
        print(f"[data] {path} not found -> generating synthetic transactions")
        df = generate_transactions()
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        make_sample(df).to_csv(SAMPLE_DATA_PATH, index=False)
        source = "synthetic"
    else:
        source = "file"
    return load_transactions(path), f"{source}:{path.name}"


def main(data_path=None, use_mlflow: bool = False) -> dict:
    t0 = time.time()
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    df, source = get_data(data_path)
    print(f"[data] {len(df):,} transactions, fraud rate {df[TARGET].mean():.3%} ({source})")
    df = add_card_history_features(df)
    train, valid, test = time_based_split(df)
    print(f"[split] train={len(train):,} valid={len(valid):,} test={len(test):,}")

    X_tr, y_tr = train[FEATURE_INPUTS], train[TARGET]
    X_va, y_va = valid[FEATURE_INPUTS], valid[TARGET]
    X_te, y_te = test[FEATURE_INPUTS], test[TARGET]

    mlflow = None
    if use_mlflow:
        import mlflow  # noqa: F811  (optional dependency)
        if not os.getenv("MLFLOW_TRACKING_URI"):
            mlflow.set_tracking_uri(f"sqlite:///{ROOT_DIR / 'mlflow.db'}")
        mlflow.set_experiment("credit-card-fraud-detection")

    # ---- 1. compare candidate models on the validation period
    results, fitted = [], {}
    for name, model in candidate_models().items():
        start = time.time()
        pipe = make_pipeline(model).fit(X_tr, y_tr)
        scores = pipe.predict_proba(X_va)[:, 1]
        thr, _ = best_f1_threshold(y_va, scores)
        m = evaluate(y_va, scores, thr, valid["amt"])
        m.update(model=name, threshold=round(thr, 4), fit_seconds=round(time.time() - start, 1))
        results.append(m)
        fitted[name] = (pipe, thr)
        print(f"[model] {name:<24} PR-AUC={m['pr_auc']:.4f} ROC-AUC={m['roc_auc']:.4f} "
              f"F1={m['f1']:.4f} ({m['fit_seconds']}s)")
        if mlflow:
            with mlflow.start_run(run_name=name):
                mlflow.log_params({"model": name, **{k: v for k, v in model.get_params().items()
                                                     if isinstance(v, (int, float, str, bool))}})
                mlflow.log_metrics({f"valid_{k}": v for k, v in m.items() if isinstance(v, (int, float))})

    comparison = pd.DataFrame(results).sort_values("pr_auc", ascending=False)
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    best_name = comparison.iloc[0]["model"]
    pipe, threshold = fitted[best_name]
    print(f"[select] best model: {best_name} (threshold={threshold:.4f})")

    # ---- 2. final, untouched test period
    test_scores = pipe.predict_proba(X_te)[:, 1]
    test_metrics = evaluate(y_te, test_scores, threshold, test["amt"])
    print(f"[test] {json.dumps(test_metrics)}")

    # ---- 3. explainability: permutation importance on raw inputs
    sub = pd.concat([valid[valid[TARGET] == 1],
                     valid[valid[TARGET] == 0].sample(15000, random_state=RANDOM_STATE)])
    imp = permutation_importance(pipe, sub[FEATURE_INPUTS], sub[TARGET], scoring="average_precision",
                                 n_repeats=3, random_state=RANDOM_STATE, n_jobs=1)
    importance = (pd.DataFrame({"feature": FEATURE_INPUTS, "importance": imp.importances_mean,
                                "std": imp.importances_std})
                  .sort_values("importance", ascending=False))
    importance.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)

    # ---- 4. save artefacts
    joblib.dump(pipe, MODEL_PATH, compress=3)
    keep = [TIMESTAMP, "category", "amt", "gender", "state", "city", "lat", "long",
            "merch_lat", "merch_long", "dob", "city_pop", *HISTORY_FEATURES, TARGET]
    scored = test[keep].copy()
    scored["fraud_score"] = test_scores.round(5)
    scored.to_csv(TEST_SCORES_PATH, index=False, compression="gzip", float_format="%.5g")

    config = {
        "model_name": best_name,
        "threshold": round(threshold, 4),
        "risk_bands": {"medium": round(threshold / 2, 4), "high": round(threshold, 4)},
        "valid_metrics": comparison.iloc[0].drop(["model"]).to_dict(),
        "test_metrics": test_metrics,
        "input_columns": MODEL_INPUT_COLUMNS,
        "history_features": HISTORY_FEATURES,
        "data_source": source,
        "n_train": len(train), "n_valid": len(valid), "n_test": len(test),
        "test_period": [str(test[TIMESTAMP].min()), str(test[TIMESTAMP].max())],
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
    }
    CONFIG_PATH.write_text(json.dumps(config, indent=2, default=float))

    if mlflow:
        with mlflow.start_run(run_name=f"final_{best_name}"):
            mlflow.log_param("threshold", threshold)
            mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items() if isinstance(v, (int, float))})
            mlflow.sklearn.log_model(
                pipe, name="model", input_example=X_te.head(3), pyfunc_predict_fn="predict_proba",
                # our own feature class + sklearn's boosting trees are safe to load
                skops_trusted_types=["fraud_detection.features.FraudFeatureBuilder",
                                     "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"])
            mlflow.log_artifact(str(CONFIG_PATH))

    print(f"[done] saved {MODEL_PATH.name} + {CONFIG_PATH.name} in {time.time() - t0:.0f}s")
    return config


if __name__ == "__main__":
    from pathlib import Path

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=None, help="CSV of transactions (Kaggle schema)")
    ap.add_argument("--mlflow", action="store_true", help="log runs to MLflow")
    args = ap.parse_args()
    main(args.data, args.mlflow)
