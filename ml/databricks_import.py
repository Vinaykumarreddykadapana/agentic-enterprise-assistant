"""
Load churn predictions exported from Databricks.

In Databricks, export customer_churn.ml_project.gold_predictions
as CSV, then run:

    python -m ml.databricks_import FILE --model-version VERSION

The file needs the columns customerID and churn_probability.
"""

import argparse

import pandas as pd

from ml.predictions import save_predictions


def load_export(path, model_version):

    frame = pd.read_csv(path, dtype={"customerID": "string"})

    missing = {"customerID", "churn_probability"} - set(
        frame.columns
    )

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    probability = pd.to_numeric(
        frame["churn_probability"], errors="coerce"
    )

    if (
        frame["customerID"].isna().any()
        or not probability.between(0, 1).all()
    ):
        raise ValueError(
            "Every row needs a customer and a probability "
            "between 0 and 1"
        )

    # Only 0 and 1 would mean labels were exported by mistake.

    if len(frame) > 10 and probability.isin([0, 1]).all():

        raise ValueError(
            "churn_probability contains labels, not probabilities"
        )

    return save_predictions(
        frame["customerID"].str.strip(), probability,
        model_version=model_version, source="databricks_batch"
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("file")
    parser.add_argument("--model-version", required=True)

    arguments = parser.parse_args()

    count = load_export(arguments.file, arguments.model_version)

    print(f"Databricks predictions stored: {count}")
