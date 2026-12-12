"""
Train and evaluate the local churn model, then score customers.

Run with: python -m ml.churn_model

This is a local scikit-learn model. It is not the model from the
separate Databricks project; see ml/databricks_import.py for that.
"""

import hashlib
import json

from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    train_test_split
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.connection import get_ingest_engine
from ml.predictions import save_predictions
from ml.risk import HIGH_RISK, MEDIUM_RISK


ARTIFACTS = Path(__file__).with_name("artifacts")

METRICS_FILE = Path("docs") / "churn-model-metrics.json"

SEED = 42

NUMERIC = ["tenure", "monthly_charges", "total_charges"]

CATEGORICAL = [
    "gender", "senior_citizen", "partner", "dependents",
    "phone_service", "internet_service", "contract",
    "payment_method"
]

FEATURES = NUMERIC + CATEGORICAL


def load_customers():

    return pd.read_sql(
        "SELECT * FROM enterprise.customers ORDER BY customer_id",
        get_ingest_engine()
    )


def prepare(frame):

    """Check the schema and return features in a fixed order."""

    missing = sorted(set(FEATURES) - set(frame.columns))

    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    features = frame[FEATURES].copy()

    for column in NUMERIC:
        features[column] = pd.to_numeric(features[column])

    # Categories as text, so True and "True" encode the same way.

    features[CATEGORICAL] = features[CATEGORICAL].astype(str)

    if features[NUMERIC].isna().any().any():
        raise ValueError("Numeric features contain missing values")

    return features


def build_model():

    # Classes are not reweighted: the risk bands need real
    # probabilities, and reweighting would inflate them.

    return make_pipeline(
        ColumnTransformer([
            ("numeric", StandardScaler(), NUMERIC),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL
            )
        ]),
        LogisticRegression(max_iter=2000, random_state=SEED)
    )


def evaluate(target, probability):

    observed, predicted = calibration_curve(
        target, probability, n_bins=10, strategy="quantile"
    )

    def at(threshold):

        flagged = probability >= threshold

        return {
            "flagged": int(flagged.sum()),
            "precision": round(float(
                precision_score(target, flagged, zero_division=0)
            ), 4),
            "recall": round(float(
                recall_score(target, flagged)
            ), 4)
        }

    return {
        "rows": len(target),
        "churn_rate": round(float(target.mean()), 4),
        "roc_auc": round(roc_auc_score(target, probability), 4),
        "pr_auc": round(
            average_precision_score(target, probability), 4
        ),
        "brier_score": round(
            brier_score_loss(target, probability), 4
        ),
        "largest_calibration_gap": round(
            float(np.abs(observed - predicted).max()), 4
        ),
        "at_medium_risk": at(MEDIUM_RISK),
        "at_high_risk": at(HIGH_RISK)
    }


def train():

    customers = load_customers()

    features = prepare(customers)

    target = customers["churn"].astype(int)

    fit_x, test_x, fit_y, test_y = train_test_split(
        features, target,
        test_size=0.2, random_state=SEED, stratify=target
    )

    held_out = evaluate(
        test_y,
        build_model().fit(fit_x, fit_y).predict_proba(test_x)[:, 1]
    )

    # Every customer is in the training data. Score each one with
    # a model that has not seen them, or scores would be too good.

    probability = cross_val_predict(
        build_model(), features, target,
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
        method="predict_proba"
    )[:, 1]

    version = "local-logreg-" + hashlib.sha256(
        pd.util.hash_pandas_object(
            features.assign(target=target)
        ).values.tobytes()
        + json.dumps([FEATURES, SEED]).encode()
    ).hexdigest()[:12]

    ARTIFACTS.mkdir(exist_ok=True)

    joblib.dump({
        "version": version,
        "model": build_model().fit(features, target),
        "reference": features
    }, ARTIFACTS / "churn_model.joblib")

    metrics = {
        "model_version": version,
        "trained_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "algorithm": "Logistic regression",
        "features": FEATURES,
        "held_out_test": held_out,
        "note": (
            "Associations in historical data, not causes. "
            "Stored scores are out-of-fold predictions."
        )
    }

    METRICS_FILE.write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    saved = save_predictions(
        customers["customer_id"], probability,
        model_version=version, source="local_model"
    )

    return metrics, saved


if __name__ == "__main__":

    results, count = train()

    print(json.dumps(results, indent=2))

    print(f"Predictions stored: {count}")
