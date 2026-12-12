"""Read stored churn predictions with the read-only agent role."""

from sqlalchemy import text

from database.agent_connection import agent_engine

from ml.risk import HIGH_RISK, MEDIUM_RISK
from ml.sentiment import PredictionUnavailableError


class CustomerNotFoundError(LookupError):
    """There is no prediction for this customer."""


LATEST_BATCH = """
    SELECT batch_id, model_version, source, prediction_date
    FROM enterprise.churn_predictions
    WHERE batch_id IS NOT NULL
    ORDER BY prediction_date DESC, prediction_id DESC
    LIMIT 1
"""


def latest_batch(connection):

    batch = connection.execute(text(LATEST_BATCH)).mappings().first()

    if batch is None:

        raise PredictionUnavailableError(
            "No churn predictions have been loaded"
        )

    provenance = {
        "model_version": batch["model_version"],
        "source": batch["source"],
        "predicted_at": batch["prediction_date"].date().isoformat()
    }

    return batch["batch_id"], provenance


def churn_risk_summary(limit=10):

    """
    Summarise predicted risk for customers who have not left.

    Customers who already churned need no retention action.
    """

    with agent_engine.connect() as connection:

        batch_id, provenance = latest_batch(connection)

        groups = connection.execute(text(
            """
            SELECT c.contract, p.risk_level, COUNT(*) AS customers
            FROM enterprise.churn_predictions p
            JOIN enterprise.customers c USING (customer_id)
            WHERE p.batch_id = :batch AND NOT c.churn
            GROUP BY c.contract, p.risk_level
            ORDER BY customers DESC
            """
        ), {"batch": batch_id}).mappings().all()

        highest = connection.execute(text(
            """
            SELECT
                p.customer_id, c.contract, p.churn_probability
            FROM enterprise.churn_predictions p
            JOIN enterprise.customers c USING (customer_id)
            WHERE p.batch_id = :batch AND NOT c.churn
            AND p.risk_level = 'high'
            ORDER BY p.churn_probability DESC, p.customer_id
            LIMIT :limit
            """
        ), {"batch": batch_id, "limit": limit}).mappings().all()

    def total(level):

        return sum(
            row["customers"] for row in groups
            if row["risk_level"] == level
        )

    return {
        **provenance,
        "current_customers": sum(
            row["customers"] for row in groups
        ),
        "high_risk_customers": total("high"),
        "medium_risk_customers": total("medium"),
        "low_risk_customers": total("low"),
        "high_risk_threshold": HIGH_RISK,
        "medium_risk_threshold": MEDIUM_RISK,
        "high_risk_by_contract": [
            {
                "contract": row["contract"],
                "customers": row["customers"]
            }
            for row in groups if row["risk_level"] == "high"
        ],
        "highest_risk": [
            {
                "customer_id": row["customer_id"],
                "contract": row["contract"],
                "churn_probability": float(row["churn_probability"])
            }
            for row in highest
        ]
    }


def customer_churn_risk(customer_id):

    with agent_engine.connect() as connection:

        batch_id, provenance = latest_batch(connection)

        row = connection.execute(text(
            """
            SELECT customer_id, churn_probability, risk_level
            FROM enterprise.churn_predictions
            WHERE batch_id = :batch AND customer_id = :customer
            """
        ), {
            "batch": batch_id, "customer": customer_id.strip()
        }).mappings().first()

    if row is None:
        raise CustomerNotFoundError()

    return {
        **provenance,
        "customer_id": row["customer_id"],
        "churn_probability": float(row["churn_probability"]),
        "risk_level": row["risk_level"]
    }
