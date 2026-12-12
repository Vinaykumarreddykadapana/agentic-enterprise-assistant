"""Client behaviour with a fake session. No server needed."""

from types import SimpleNamespace

import pytest

from config.settings import settings

from tools import mcp_client
from tools.mcp_client import (
    MCPConnection,
    MCPToolError,
    parse_result,
    record_calls
)


def result(content, is_error=False):

    return SimpleNamespace(
        isError=is_error,
        structuredContent=content
    )


def test_successful_response():

    assert parse_result(
        result({"ok": True, "data": {"tables": []}}), "id"
    ) == {"tables": []}


def test_tool_error_is_preserved():

    with pytest.raises(MCPToolError) as error:

        parse_result(result({
            "ok": False,
            "error": {
                "code": "DATABASE_UNAVAILABLE",
                "message": "The database is unavailable",
                "retryable": True
            }
        }), "abc")

    assert error.value.code == "DATABASE_UNAVAILABLE"
    assert error.value.retryable is True
    assert error.value.correlation_id == "abc"


@pytest.mark.parametrize("content", [
    None,
    {},
    {"ok": True},
    {"ok": True, "data": "text"},
    {"ok": False, "error": None},
])
def test_malformed_response(content):

    with pytest.raises(MCPToolError) as error:
        parse_result(result(content), "id")

    assert error.value.code == "MALFORMED_RESPONSE"


def scripted_connection(monkeypatch, outcomes):

    monkeypatch.setattr(mcp_client, "RETRY_DELAY_SECONDS", 0)
    monkeypatch.setattr(settings, "MCP_MAX_RETRIES", 1)

    connection = MCPConnection()

    remaining = iter(outcomes)

    def call_once(*_):

        outcome = next(remaining)

        if isinstance(outcome, Exception):
            raise outcome

        return outcome

    monkeypatch.setattr(connection, "_call_once", call_once)

    return connection


def test_transient_failure_is_retried_and_recorded(monkeypatch):

    connection = scripted_connection(monkeypatch, [
        MCPToolError("MCP_UNAVAILABLE", "x", retryable=True),
        {"tables": []}
    ])

    with record_calls() as calls:
        assert connection.call("list_tables") == {"tables": []}

    assert len(calls) == 1
    assert calls[0]["status"] == "ok"
    assert calls[0]["attempts"] == 2
    assert "code" not in calls[0]


def test_retries_are_bounded(monkeypatch):

    failure = MCPToolError(
        "DATABASE_UNAVAILABLE", "x", retryable=True
    )

    connection = scripted_connection(monkeypatch, [failure] * 5)

    with record_calls() as calls, pytest.raises(MCPToolError):
        connection.call("list_tables")

    assert calls[0]["attempts"] == 2
    assert calls[0]["code"] == "DATABASE_UNAVAILABLE"


def test_permanent_failure_is_not_retried(monkeypatch):

    connection = scripted_connection(monkeypatch, [
        MCPToolError("SQL_REJECTED", "x"),
        {"unexpected": "second call"}
    ])

    with pytest.raises(MCPToolError) as error:
        connection.call("execute_readonly_sql")

    assert error.value.code == "SQL_REJECTED"


def test_server_gets_no_admin_or_llm_credentials(monkeypatch):

    monkeypatch.setenv("DATABASE_URL", "admin")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "key")
    monkeypatch.setenv("AGENT_DATABASE_URL", "agent")

    environment = mcp_client.server_parameters().env

    assert environment["AGENT_DATABASE_URL"] == "agent"
    assert "DATABASE_URL" not in environment
    assert "AZURE_OPENAI_API_KEY" not in environment
