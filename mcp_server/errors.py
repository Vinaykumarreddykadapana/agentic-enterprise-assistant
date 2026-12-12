"""Map backend exceptions to errors that are safe to return."""

from sqlalchemy.exc import DBAPIError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from mcp_server.models import ToolError

from ml.sentiment import PredictionUnavailableError

from rag.retriever import EmbeddingError

from tools.prediction_reader import CustomerNotFoundError
from tools.schema_reader import TableNotAllowedError
from tools.sql_executor import UnsafeRoleError
from tools.sql_validator import SQLValidationError


class DocumentNotFoundError(LookupError):
    """The document does not exist or is not authorised."""


def to_tool_error(error: Exception) -> ToolError:

    """
    Never pass an unknown exception message to the client:
    it may contain SQL, row values or connection details.
    """

    if isinstance(error, SQLValidationError):

        return ToolError(
            code="SQL_REJECTED",
            message=str(error),
            retryable=False
        )

    if isinstance(error, TableNotAllowedError):

        return ToolError(
            code="TABLE_NOT_ALLOWED",
            message=str(error),
            retryable=False
        )

    if isinstance(error, DocumentNotFoundError):

        return ToolError(
            code="NOT_FOUND",
            message="Document not found",
            retryable=False
        )

    if isinstance(error, CustomerNotFoundError):

        return ToolError(
            code="NOT_FOUND",
            message="No prediction exists for this customer",
            retryable=False
        )

    if isinstance(error, PredictionUnavailableError):

        return ToolError(
            code="PREDICTION_UNAVAILABLE",
            message=str(error),
            retryable=error.retryable
        )

    if isinstance(error, UnsafeRoleError):

        return ToolError(
            code="UNSAFE_DATABASE_ROLE",
            message=(
                "SQL is disabled because the configured "
                "database role is not read-only"
            ),
            retryable=False
        )

    if isinstance(error, EmbeddingError):

        return ToolError(
            code="EMBEDDING_FAILED",
            message="The search query could not be embedded",
            retryable=False
        )

    if isinstance(error, DBAPIError):

        return database_error(error)

    if isinstance(error, PoolTimeoutError):

        return database_unavailable()

    if isinstance(error, ValueError):

        return ToolError(
            code="INVALID_ARGUMENT",
            message="A tool argument is invalid",
            retryable=False
        )

    return ToolError(
        code="INTERNAL_ERROR",
        message="The tool failed unexpectedly",
        retryable=False
    )


def database_unavailable():

    return ToolError(
        code="DATABASE_UNAVAILABLE",
        message="The database is unavailable",
        retryable=True
    )


def database_error(error: DBAPIError) -> ToolError:

    state = getattr(error.orig, "sqlstate", None) or ""

    if state == "57014":

        return ToolError(
            code="QUERY_TIMEOUT",
            message="The query exceeded the time limit",
            retryable=False
        )

    if state == "42501":

        return ToolError(
            code="PERMISSION_DENIED",
            message="The database role cannot perform this query",
            retryable=False
        )

    if (
        error.connection_invalidated
        or state.startswith(("08", "53", "57P"))
        or (isinstance(error, OperationalError) and not state)
    ):

        return database_unavailable()

    return ToolError(
        code="QUERY_FAILED",
        message=(
            "The query refers to an unknown column or is invalid"
            if state.startswith("42")
            else "The query could not be executed"
        ),
        retryable=False
    )
