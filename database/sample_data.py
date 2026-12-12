"""
Generate fictional customers for development and CI.

    python -m database.sample_data

Use this only if you do not have the Telco dataset. Refuses to run
if customers already exist, so it never mixes with real data.
"""

import numpy as np
import pandas as pd

from sqlalchemy import text

from database.connection import engine
from database.ingest_customers import load_data, transform_data


def generate(count=2000, seed=42):

    random = np.random.default_rng(seed)

    contract = random.choice(
        ["Month-to-month", "One year", "Two year"],
        count, p=[0.55, 0.21, 0.24]
    )

    tenure = random.integers(0, 73, count)

    monthly = random.uniform(18, 119, count).round(2)

    # Invented relationship, only so that a model can learn.

    score = (
        -1.6
        + 1.8 * (contract == "Month-to-month")
        - 1.2 * (contract == "Two year")
        - 0.035 * tenure
        + 0.018 * monthly
    )

    churn = random.random(count) < 1 / (1 + np.exp(-score))

    def choose(*values):
        return random.choice(values, count)

    return pd.DataFrame({
        "customerID": [
            f"SAMPLE-{number:05d}" for number in range(count)
        ],
        "gender": choose("Female", "Male"),
        "SeniorCitizen": choose(0, 1),
        "Partner": choose("Yes", "No"),
        "Dependents": choose("Yes", "No"),
        "tenure": tenure,
        "PhoneService": choose("Yes", "No"),
        "InternetService": choose("DSL", "Fiber optic", "No"),
        "Contract": contract,
        "PaymentMethod": choose(
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ),
        "MonthlyCharges": monthly,
        "TotalCharges": (monthly * tenure).round(2),
        "Churn": np.where(churn, "Yes", "No")
    })


if __name__ == "__main__":

    with engine.connect() as connection:

        if connection.execute(text(
            "SELECT EXISTS (SELECT 1 FROM enterprise.customers)"
        )).scalar():

            raise SystemExit("Customers already exist. Stopped.")

    load_data(transform_data(generate()))
