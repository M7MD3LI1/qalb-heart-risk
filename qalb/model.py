"""Training pipeline: preprocessing, model comparison, calibration, metrics."""
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, load_dataset

ROOT = Path(__file__).resolve().parent.parent
RANDOM_STATE = 42


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])


def build_candidates() -> dict:
    return {
        "logistic_regression": Pipeline([
            ("prep", build_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "random_forest": Pipeline([
            ("prep", build_preprocessor()),
            ("clf", RandomForestClassifier(
                n_estimators=400, min_samples_leaf=2,
                random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
    }


def _metrics(y_true, proba) -> dict:
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "brier_score": round(float(brier_score_loss(y_true, proba)), 4),
    }


def train(output_dir: Path | None = None) -> dict:
    """Train end to end and write metrics.json / CSV reports + model artifact."""
    started = time.time()
    root = output_dir or ROOT
    X, y = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_candidates()
    cv_results = {}
    for name, pipe in candidates.items():
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        cv_results[name] = {
            "cv_roc_auc_mean": round(float(scores.mean()), 4),
            "cv_roc_auc_std": round(float(scores.std()), 4),
        }
    best_name = max(cv_results, key=lambda n: cv_results[n]["cv_roc_auc_mean"])

    # Uncalibrated reference fitted on the training split only.
    uncalibrated = candidates[best_name].fit(X_train, y_train)
    proba_before = uncalibrated.predict_proba(X_test)[:, 1]

    # Sigmoid (Platt) calibration: with ~240 training rows, isotonic
    # regression would overfit its many free parameters, so the smoother
    # two-parameter sigmoid is the safer choice at this sample size.
    calibrated = CalibratedClassifierCV(
        build_candidates()[best_name], method="sigmoid", cv=5)
    calibrated.fit(X_train, y_train)
    proba_after = calibrated.predict_proba(X_test)[:, 1]

    held_out = _metrics(y_test, proba_after)
    cm = confusion_matrix(y_test, (proba_after >= 0.5).astype(int))

    importance = permutation_importance(
        calibrated, X_test, y_test, n_repeats=20,
        random_state=RANDOM_STATE, scoring="roc_auc")
    importance_df = pd.DataFrame({
        "feature": FEATURES,
        "importance_mean": importance.importances_mean.round(4),
        "importance_std": importance.importances_std.round(4),
    }).sort_values("importance_mean", ascending=False)

    metrics = {
        "dataset": "UCI Heart Disease (Cleveland), processed.cleveland.data",
        "n_rows": int(len(X)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "positive_rate": round(float(y.mean()), 4),
        "missing_values_total": int(X.isna().sum().sum()),
        "model_comparison_cv_on_train": cv_results,
        "selected_model": best_name,
        "calibration": "sigmoid (Platt), CalibratedClassifierCV cv=5",
        "held_out_test": held_out,
        "brier_before_calibration": round(float(brier_score_loss(y_test, proba_before)), 4),
        "brier_after_calibration": held_out["brier_score"],
        "confusion_matrix": cm.tolist(),
        "training_seconds": round(time.time() - started, 2),
    }

    root.mkdir(parents=True, exist_ok=True)
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    importance_df.to_csv(root / "feature_importance.csv", index=False)
    pd.DataFrame(cm, index=["actual_0", "actual_1"],
                 columns=["predicted_0", "predicted_1"]).to_csv(
        root / "confusion_matrix.csv")
    artifacts = root / "artifacts"
    artifacts.mkdir(exist_ok=True)
    with open(artifacts / "model.pkl", "wb") as fh:
        pickle.dump(calibrated, fh)
    return metrics
