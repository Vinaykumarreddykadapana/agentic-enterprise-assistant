from time import perf_counter
from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import text

from database.agent_connection import agent_engine

from tools.sql_validator import validate_sql


MAX_ROWS = 500


class UnsafeRoleError(RuntimeError):
    """The configured database role is not read-only."""


def verify_read_only_role(connection):

    """
    Refuse to run generated SQL with a privileged role.

    SQL validation is defence in depth. The database role
    is the real boundary, so check it before every query.
    """

    unsafe = connection.execute(text(
        """
        SELECT
            (
                SELECT rolsuper
                    OR rolcreaterole
                    OR rolcreatedb
                    OR rolbypassrls
                FROM pg_roles
                WHERE rolname = current_user
            )
            OR has_schema_privilege('enterprise', 'CREATE')
            OR EXISTS (
                SELECT 1
                FROM pg_class c
                JOIN pg_namespace n
                    ON n.oid = c.relnamespace
                WHERE n.nspname = 'enterprise'
                AND c.relkind IN ('r', 'p', 'v', 'm')
                AND has_table_privilege(
                    c.oid,
                    'INSERT, UPDATE, DELETE, TRUNCATE'
                )
            )
        """
    )).scalar()

    if unsafe is not False:

        raise UnsafeRoleError(
            "AGENT_DATABASE_URL must use a read-only role"
        )


def serialise(value):

    if isinstance(value, Decimal):
        return str(value)

    if isinstance(value, (date, datetime)):
        return value.isoformat()

    if value is None or isinstance(
        value, (str, int, float, bool)
    ):
        return value

    return str(value)


def execute_sql(query: str, max_rows: int = MAX_ROWS):

    if not 1 <= max_rows <= MAX_ROWS:

        raise ValueError(
            f"max_rows must be between 1 and {MAX_ROWS}"
        )

    safe_query = validate_sql(query)

    start = perf_counter()

    # Fetch one additional row to detect truncation.
    bounded_query = f"""
        SELECT *
        FROM ({safe_query}) AS agent_result
        LIMIT {max_rows + 1}
    """

    # Stop SQLAlchemy from reading ':word' inside a string
    # literal as a bind parameter.

    bounded_query = bounded_query.replace(":", "\\:")

    with agent_engine.begin() as connection:

        connection.execute(
            text("SET TRANSACTION READ ONLY")
        )

        connection.execute(
            text("SET LOCAL statement_timeout = '10s'")
        )

        verify_read_only_role(connection)

        result = connection.execute(
            text(bounded_query)
        )

        columns = list(result.keys())

        rows = result.mappings().all()

    truncated = len(rows) > max_rows

    records = [

        {
            key: serialise(value)
            for key, value in row.items()
        }

        for row in rows[:max_rows]

    ]

    return {

        "sql": safe_query,

        "columns": columns,

        "records": records,

        "row_count": len(records),

        "truncated": truncated,

        "execution_seconds": round(
            perf_counter() - start,
            4
        )

    }


if __name__ == "__main__":

    result = execute_sql(
        """
        SELECT *
        FROM enterprise.v_churn_summary
        ORDER BY churn_rate DESC
        """
    )

    print(result)