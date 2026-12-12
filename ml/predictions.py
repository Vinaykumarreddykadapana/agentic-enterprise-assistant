"""Store a batch of churn predictions."""

import hashlib

from sqlalchemy import text

from ml.connection import get_ingest_engine
from ml.risk import risk_level


SOURCES = ("local_model", "databricks_batch")


def save_predictions(
    customer_ids, probabilities, model_version, source
):

    """
    Store one probability per customer, all or nothing.

    The batch ID comes from the content, so loading the same
    batch again changes nothing.
    """

    if source not in SOURCES:
        raise ValueError(f"Unknown source: {source}")

    if not 1 <= len(model_version) <= 50:
        raise ValueError("A model version needs 1 to 50 characters")

    rows = [
        {
            "customer_id": str(customer_id),
            "probability": round(float(probability), 5)
        }
        for customer_id, probability in zip(
            customer_ids, probabilities, strict=True
        )
    ]

    if not rows:
        raise ValueError("There are no predictions")

    if len({row["customer_id"] for row in rows}) != len(rows):
        raise ValueError("A customer appears more than once")

    batch_id = hashlib.sha256(repr([
        source, model_version,
        sorted(tuple(row.values()) for row in rows)
    ]).encode()).hexdigest()

    for row in rows:

        row.update(
            risk=risk_level(row["probability"]),
            version=model_version,
            source=source,
            batch=batch_id
        )

    with get_ingest_engine().begin() as connection:

        known = set(connection.execute(text(
            "SELECT customer_id FROM enterprise.customers"
        )).scalars())

        unknown = {row["customer_id"] for row in rows} - known

        if unknown:

            raise ValueError(
                f"{len(unknown)} customers are not in the database"
            )

        connection.execute(text(
            """
            INSERT INTO enterprise.churn_predictions (
                customer_id, churn_probability, risk_level,
                model_version, source, batch_id
            )
            VALUES (
                :customer_id, :probability, :risk,
                :version, :source, :batch
            )
            ON CONFLICT (batch_id, customer_id)
            DO UPDATE SET prediction_date = CURRENT_TIMESTAMP
            """
        ), rows)

    return len(rows)
