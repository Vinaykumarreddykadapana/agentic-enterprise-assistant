"""
Compare current customers with the model's training data.

Run with: python -m ml.monitoring

Uses the population stability index (PSI). A common rule of thumb:
below 0.1 is stable, above 0.25 needs investigation.
"""

import json

import joblib
import numpy as np
import pandas as pd

from ml.churn_model import (
    ARTIFACTS,
    NUMERIC,
    load_customers,
    prepare
)


ALERT = 0.25


def stability_index(reference, current):

    if pd.api.types.is_numeric_dtype(reference):

        edges = np.unique(
            np.quantile(reference, np.linspace(0, 1, 11))
        )[1:-1]

        reference = np.digitize(reference, edges)
        current = np.digitize(current, edges)

    groups = np.union1d(np.unique(reference), np.unique(current))

    def shares(values):

        values = np.asarray(values)

        share = np.array([
            (values == group).mean() for group in groups
        ])

        return np.clip(share, 1e-4, None)

    expected, actual = shares(reference), shares(current)

    return float(
        ((actual - expected) * np.log(actual / expected)).sum()
    )


def check_drift(reference, current):

    scores = {
        column: round(
            stability_index(reference[column], current[column]), 4
        )
        for column in reference.columns
    }

    return {
        "psi": scores,
        "drifted": [
            column for column, score in scores.items()
            if score > ALERT
        ]
    }


if __name__ == "__main__":

    saved = joblib.load(ARTIFACTS / "churn_model.joblib")

    assert set(NUMERIC) <= set(saved["reference"].columns)

    print(json.dumps({
        "model_version": saved["version"],
        **check_drift(saved["reference"], prepare(load_customers()))
    }, indent=2))
