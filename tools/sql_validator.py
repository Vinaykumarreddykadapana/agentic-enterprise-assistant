import sqlglot

from sqlglot import exp
from sqlglot.errors import SqlglotError

from database.schema_context import ALLOWED_TABLES


BLOCKED_EXPRESSIONS = {

    "Insert", "Update", "Delete",
    "Drop", "Create", "Alter",
    "TruncateTable", "Command",
    "Copy", "Merge", "Grant",
    "Revoke", "Transaction",
    "Commit", "Rollback",
    "Into", "Lock"

}


ALLOWED_FUNCTIONS = {

    "COUNT", "SUM", "AVG", "MIN", "MAX",
    "ROUND", "COALESCE", "NULLIF",
    "DATE_TRUNC", "EXTRACT",
    "LAG", "LEAD", "ROW_NUMBER",
    "RANK", "DENSE_RANK",
    "CAST", "LOWER", "UPPER",
    "ABS", "CEIL", "FLOOR",
    "CURRENT_DATE", "CURRENT_TIMESTAMP"

}


# Operators that sqlglot models as functions.

ALLOWED_OPERATORS = (
    exp.And,
    exp.Or,
    exp.Case,
    exp.If,
    exp.Exists
)


# PostgreSQL evaluates these as functions even though
# they are written like column names.

BLOCKED_KEYWORDS = {
    "user",
    "current_role",
    "current_user",
    "session_user",
    "system_user"
}


class SQLValidationError(ValueError):
    """The query is not permitted by the SQL policy."""


def normalise_identifier(identifier):

    """Fold case as PostgreSQL does: only when unquoted."""

    if identifier is None:
        return ""

    if identifier.args.get("quoted"):
        return identifier.name

    return identifier.name.lower()


def refers_to_cte(table):

    """
    Report whether an unqualified name resolves to a CTE.

    A CTE is visible to the query that declares it and to
    the CTEs declared after it. Anywhere else PostgreSQL
    looks for a physical relation, including in pg_catalog,
    so a matching name alone is not sufficient.
    """

    name = normalise_identifier(table.this)

    child = table
    parent = table.parent

    while parent is not None:

        if isinstance(parent, exp.With):

            visible = parent.expressions

            if not parent.args.get("recursive"):

                position = next(
                    index
                    for index, cte in enumerate(visible)
                    if cte is child
                )

                visible = visible[:position]

        else:

            # sqlglot names this argument "with_"; older
            # versions use "with".

            with_clause = (
                parent.args.get("with_")
                or parent.args.get("with")
            )

            visible = (
                with_clause.expressions
                if with_clause and with_clause is not child
                else []
            )

        if any(
            normalise_identifier(
                cte.args["alias"].this
            ) == name
            for cte in visible
        ):
            return True

        child = parent
        parent = parent.parent

    return False


def validate_sql(query: str) -> str:

    """Return normalised SQL, or raise SQLValidationError."""

    try:

        return _validate(query)

    except SQLValidationError:

        raise

    except SqlglotError as error:

        raise SQLValidationError(
            "SQL could not be parsed"
        ) from error

    except RecursionError as error:

        raise SQLValidationError(
            "SQL is too complex"
        ) from error


def _validate(query: str) -> str:

    if not query.strip():
        raise SQLValidationError("SQL cannot be empty")

    if len(query) > 10000:
        raise SQLValidationError("SQL is too long")

    statements = sqlglot.parse(
        query,
        read="postgres"
    )

    if len(statements) != 1:
        raise SQLValidationError(
            "Only one SQL statement is allowed"
        )

    statement = statements[0]

    if not isinstance(statement, exp.Select):
        raise SQLValidationError(
            "Only SELECT queries are allowed"
        )

    for node in statement.walk():

        if type(node).__name__ in BLOCKED_EXPRESSIONS:
            raise SQLValidationError(
                f"Blocked operation: {type(node).__name__}"
            )

    # Restrict functions, including anonymous
    # PostgreSQL function calls.

    for function in statement.find_all(exp.Func):

        if isinstance(function, ALLOWED_OPERATORS):
            continue

        if isinstance(function, exp.Anonymous):
            name = function.name.upper()
        else:
            name = function.sql_name().upper()

        if name not in ALLOWED_FUNCTIONS:
            raise SQLValidationError(
                f"Function not allowed: {name}"
            )

    for column in statement.find_all(exp.Column):

        if (
            not column.table
            and not column.this.args.get("quoted")
            and column.name.lower() in BLOCKED_KEYWORDS
        ):
            raise SQLValidationError(
                f"Function not allowed: {column.name.upper()}"
            )

    # Casts such as 'name'::regclass look up catalog objects.

    if statement.find(exp.ObjectIdentifier):
        raise SQLValidationError(
            "Object identifier types are not allowed"
        )

    approved_table_found = False

    for table in statement.find_all(exp.Table):

        name = normalise_identifier(table.this)
        schema = normalise_identifier(table.args.get("db"))

        if table.catalog:
            raise SQLValidationError(
                "Catalog references are not allowed"
            )

        if not schema and refers_to_cte(table):
            continue

        if schema != "enterprise":
            raise SQLValidationError(
                "Only enterprise schema is allowed"
            )

        if name not in ALLOWED_TABLES:
            raise SQLValidationError(
                f"Table not allowed: {name}"
            )

        approved_table_found = True

    if not approved_table_found:
        raise SQLValidationError(
            "An approved business table is required"
        )

    return statement.sql(dialect="postgres")
