from sqlalchemy import text

from database.agent_connection import agent_engine

from database.schema_context import (
    ALLOWED_TABLES,
    COLUMN_NOTES,
    SCHEMA_NAME,
    TABLE_DESCRIPTIONS
)


class TableNotAllowedError(ValueError):
    """The table is unknown or not approved."""


def list_approved_tables():

    """List approved relations that the agent role can read."""

    with agent_engine.connect() as connection:

        rows = connection.execute(
            text(
                """
                SELECT table_name, table_type
                FROM information_schema.tables
                WHERE table_schema = :schema
                AND table_name = ANY(:names)
                ORDER BY table_type, table_name
                """
            ),
            {
                "schema": SCHEMA_NAME,
                "names": sorted(ALLOWED_TABLES)
            }
        ).all()

    return [

        {
            "name": f"{SCHEMA_NAME}.{name}",
            "type": "view" if kind == "VIEW" else "table",
            "description": TABLE_DESCRIPTIONS.get(name, "")
        }

        for name, kind in rows

    ]


def describe_approved_table(table_name: str):

    """Return column metadata for one approved relation."""

    name = table_name.strip().lower()

    name = name.removeprefix(f"{SCHEMA_NAME}.")

    if name not in ALLOWED_TABLES:

        # The name may be untrusted, so do not echo it.

        raise TableNotAllowedError("Table is not approved")

    with agent_engine.connect() as connection:

        rows = connection.execute(
            text(
                """
                SELECT column_name, data_type, is_nullable
                FROM information_schema.columns
                WHERE table_schema = :schema
                AND table_name = :name
                ORDER BY ordinal_position
                """
            ),
            {"schema": SCHEMA_NAME, "name": name}
        ).all()

    if not rows:

        raise TableNotAllowedError("Table is not available")

    return {

        "name": f"{SCHEMA_NAME}.{name}",

        "description": TABLE_DESCRIPTIONS.get(name, ""),

        "columns": [

            {
                "name": column,
                "data_type": data_type,
                "nullable": nullable == "YES",
                "note": COLUMN_NOTES.get((name, column), "")
            }

            for column, data_type, nullable in rows

        ]

    }
