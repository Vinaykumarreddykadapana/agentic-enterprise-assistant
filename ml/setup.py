"""
Prepare the prediction table and its ingestion role.

Run with: python -m ml.setup

Uses the administrator connection. Safe to run again.
"""

from psycopg import sql
from sqlalchemy.engine import make_url

from config.settings import settings

from memory.setup import admin_connection


MIGRATION = """
ALTER TABLE enterprise.churn_predictions
    ADD COLUMN IF NOT EXISTS source VARCHAR(50),
    ADD COLUMN IF NOT EXISTS batch_id VARCHAR(64);

CREATE UNIQUE INDEX IF NOT EXISTS idx_predictions_batch_customer
ON enterprise.churn_predictions (batch_id, customer_id);
"""


def setup():

    if not settings.INGEST_DATABASE_URL:
        raise SystemExit("Set INGEST_DATABASE_URL in .env first.")

    target = make_url(settings.INGEST_DATABASE_URL)

    role = sql.Identifier(target.username)

    with admin_connection(target.database) as connection:

        connection.execute(MIGRATION, prepare=False)

        if not connection.execute(
            "SELECT 1 FROM pg_roles WHERE rolname = %s",
            (target.username,)
        ).fetchone():

            connection.execute(
                sql.SQL("CREATE ROLE {} LOGIN").format(role)
            )

        connection.execute(sql.SQL(
            "ALTER ROLE {} WITH PASSWORD {} NOSUPERUSER "
            "NOCREATEDB NOCREATEROLE NOBYPASSRLS"
        ).format(role, sql.Literal(target.password)))

        for statement in (
            "GRANT CONNECT ON DATABASE {database} TO {role}",
            "GRANT USAGE ON SCHEMA enterprise TO {role}",
            "GRANT SELECT ON enterprise.customers TO {role}",
            "GRANT SELECT, INSERT, UPDATE "
            "ON enterprise.churn_predictions TO {role}",
            "GRANT USAGE ON SEQUENCE enterprise."
            "churn_predictions_prediction_id_seq TO {role}"
        ):

            connection.execute(sql.SQL(statement).format(
                database=sql.Identifier(target.database),
                role=role
            ))

    print("Prediction table and ingestion role ready")


if __name__ == "__main__":

    setup()
