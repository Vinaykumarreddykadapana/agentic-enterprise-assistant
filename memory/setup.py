"""
Create the memory database, its restricted role and tables.

Run with: python -m memory.setup

Safe to run again. Uses the administrator connection, which the
application itself never uses for memory.
"""

from pathlib import Path

import psycopg

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg import sql
from psycopg.rows import dict_row
from sqlalchemy.engine import make_url

from config.settings import settings


SCHEMA = Path(__file__).with_name("schema.sql")

# The application only reads accounts and only appends to the
# audit log. Everything else it manages itself.

FULL_ACCESS = (
    "conversation_threads",
    "conversation_messages",
    "workflow_runs",
    "approvals",
    "user_memories",
    "checkpoints",
    "checkpoint_blobs",
    "checkpoint_writes"
)


def admin_connection(database, **options):

    url = make_url(settings.DATABASE_URL).set(
        drivername="postgresql",
        database=database
    )

    return psycopg.connect(
        url.render_as_string(hide_password=False),
        autocommit=True,
        **options
    )


def create_database(target):

    role = sql.Identifier(target.username)
    database = sql.Identifier(target.database)
    business = make_url(settings.DATABASE_URL).database

    with admin_connection(business) as connection:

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

        if not connection.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s",
            (target.database,)
        ).fetchone():

            connection.execute(
                sql.SQL("CREATE DATABASE {}").format(database)
            )

        # By default every role can connect to every database.
        # Keep the existing application roles working, then
        # close both databases to everyone else.

        for name in ("enterprise_agent", "enterprise_research"):

            if connection.execute(
                "SELECT 1 FROM pg_roles WHERE rolname = %s",
                (name,)
            ).fetchone():

                connection.execute(sql.SQL(
                    "GRANT CONNECT ON DATABASE {} TO {}"
                ).format(
                    sql.Identifier(business),
                    sql.Identifier(name)
                ))

        for name in (business, target.database):

            connection.execute(sql.SQL(
                "REVOKE CONNECT, TEMPORARY "
                "ON DATABASE {} FROM PUBLIC"
            ).format(sql.Identifier(name)))

        connection.execute(sql.SQL(
            "GRANT CONNECT ON DATABASE {} TO {}"
        ).format(database, role))


def create_tables(target):

    role = sql.Identifier(target.username)

    with admin_connection(
        target.database,
        row_factory=dict_row,
        prepare_threshold=0
    ) as connection:

        connection.execute(
            "CREATE EXTENSION IF NOT EXISTS vector"
        )

        connection.execute(
            SCHEMA.read_text(encoding="utf-8"),
            prepare=False
        )

        # Creates and migrates the LangGraph checkpoint tables.

        PostgresSaver(connection).setup()

        connection.execute(
            "REVOKE CREATE ON SCHEMA public FROM PUBLIC"
        )

        connection.execute(sql.SQL(
            "GRANT USAGE ON SCHEMA public TO {}"
        ).format(role))

        connection.execute(sql.SQL(
            "GRANT SELECT, INSERT, UPDATE, DELETE ON {} TO {}"
        ).format(
            sql.SQL(", ").join(map(sql.Identifier, FULL_ACCESS)),
            role
        ))

        connection.execute(sql.SQL(
            "GRANT SELECT ON app_users, checkpoint_migrations TO {}"
        ).format(role))

        connection.execute(sql.SQL(
            "GRANT SELECT, INSERT ON audit_logs TO {}"
        ).format(role))


def setup():

    if not settings.MEMORY_DATABASE_URL:

        raise SystemExit(
            "Set MEMORY_DATABASE_URL in .env first. "
            "See .env.example."
        )

    target = make_url(settings.MEMORY_DATABASE_URL)

    create_database(target)

    create_tables(target)

    print(f"Memory database ready: {target.database}")


if __name__ == "__main__":

    setup()
