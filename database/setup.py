"""
Create the database objects and roles for a new installation.

Run with: python -m database.setup

Safe to run again. It never deletes or replaces data.
"""

from pathlib import Path

from psycopg import sql
from sqlalchemy.engine import make_url

from config.settings import settings

from database.security import configure_agent_role

from memory.setup import admin_connection, setup as setup_memory

from ml.setup import setup as setup_predictions


FOLDER = Path(__file__).parent


def create_research_role():

    target = make_url(settings.RESEARCH_DATABASE_URL)

    role = sql.Identifier(target.username)

    with admin_connection(target.database) as connection:

        if not connection.execute(
            "SELECT 1 FROM pg_roles WHERE rolname = %s",
            (target.username,)
        ).fetchone():

            connection.execute(
                sql.SQL("CREATE ROLE {} LOGIN").format(role)
            )

        for statement in (
            "ALTER ROLE {role} WITH PASSWORD {password} "
            "NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS",
            "GRANT CONNECT ON DATABASE {database} TO {role}",
            "GRANT USAGE ON SCHEMA enterprise TO {role}",
            "GRANT SELECT ON enterprise.documents TO {role}",
            "ALTER ROLE {role} "
            "SET default_transaction_read_only = on",
            "ALTER ROLE {role} SET statement_timeout = '10s'"
        ):

            connection.execute(sql.SQL(statement).format(
                role=role,
                password=sql.Literal(target.password),
                database=sql.Identifier(target.database)
            ))

    print("Read-only research role configured")


def setup():

    database = make_url(settings.DATABASE_URL).database

    with admin_connection(database) as connection:

        for name in ("schema.sql", "views.sql"):

            connection.execute(
                (FOLDER / name).read_text(encoding="utf-8"),
                prepare=False
            )

    print("Business tables and views ready")

    configure_agent_role()

    create_research_role()

    setup_predictions()

    setup_memory()


if __name__ == "__main__":

    setup()
