"""Live tests: a real server process over stdio."""

import asyncio
import os
import signal
import subprocess

import pytest

from sqlalchemy.engine import make_url

from config.settings import settings

from tools import mcp_client
from tools.mcp_client import (
    MCPConnection,
    MCPToolError,
    open_client,
    server_parameters
)


CHURN_SQL = """
    SELECT COUNT(*) AS total
    FROM enterprise.customers
    WHERE churn AND tenure > 0
"""


def server_processes():

    output = subprocess.run(
        ["pgrep", "-P", str(os.getpid()),
         "-f", "mcp_server.server"],
        capture_output=True,
        text=True
    ).stdout

    return {int(pid) for pid in output.split()}


def parameters(**environment):

    result = server_parameters()

    result.env.update(environment)

    return result


async def error_code(client, tool, arguments, **options):

    with pytest.raises(MCPToolError) as error:
        await client.call(tool, arguments, **options)

    return error.value.code


@pytest.mark.asyncio
async def test_every_tool_and_clean_shutdown():

    before = server_processes()

    async with open_client() as client:

        assert server_processes() - before

        assert set(await client.list_tools()) == {
            "list_tables",
            "describe_table",
            "execute_readonly_sql",
            "search_documents",
            "get_document",
            "summarize_churn_risk",
            "get_churn_risk",
            "predict_sentiment"
        }

        tables = (await client.call("list_tables"))["tables"]

        assert len(tables) == 8

        assert "enterprise.documents" not in {
            table["name"] for table in tables
        }

        table = await client.call(
            "describe_table", {"table_name": "customers"}
        )

        assert "churn" in {
            column["name"] for column in table["columns"]
        }

        query = await client.call(
            "execute_readonly_sql", {"query": CHURN_SQL}
        )

        assert query["records"][0]["total"] > 0

        matches = (await client.call(
            "search_documents",
            {"query": "customer retention discount", "top_k": 2}
        ))["documents"]

        assert matches[0]["document_name"] == (
            "customer_retention_policy.txt"
        )

        assert (
            matches[0]["similarity"] >= matches[1]["similarity"]
        )

        document = await client.call(
            "get_document",
            {"document_id": matches[0]["document_id"]}
        )

        assert document["content"] == matches[0]["content"]

    assert server_processes() == before


@pytest.mark.asyncio
async def test_invalid_requests():

    async with open_client() as client:

        for tool, arguments, code in [
            ("execute_readonly_sql",
             {"query": "DELETE FROM enterprise.sales"},
             "SQL_REJECTED"),
            ("execute_readonly_sql", {}, "INVALID_ARGUMENT"),
            ("describe_table",
             {"table_name": "documents"}, "TABLE_NOT_ALLOWED"),
            ("describe_table",
             {"table_name": "sales'; DROP TABLE x; --"},
             "TABLE_NOT_ALLOWED"),
            ("search_documents",
             {"query": "x", "top_k": 1000}, "INVALID_ARGUMENT"),
            ("search_documents",
             {"query": "   "}, "INVALID_ARGUMENT"),
            ("get_document",
             {"document_id": 999999999}, "NOT_FOUND"),
            ("no_such_tool", {}, "INVALID_ARGUMENT"),
        ]:
            assert await error_code(
                client, tool, arguments
            ) == code, (tool, arguments)

        empty = await client.call(
            "search_documents",
            {"query": "retention", "min_similarity": 1}
        )

        assert empty == {"documents": []}


@pytest.mark.asyncio
async def test_timeout_leaves_the_session_usable():

    slow = """
        SELECT COUNT(*) FROM enterprise.sales a, enterprise.sales b
        WHERE a.amount + b.amount > 1
    """

    async with open_client() as client:

        assert await error_code(
            client,
            "execute_readonly_sql",
            {"query": slow},
            timeout=0.5
        ) == "MCP_TIMEOUT"

        assert (await client.call("list_tables"))["tables"]


@pytest.mark.asyncio
async def test_document_scope_and_row_limit_come_from_config():

    async with open_client(parameters(
        MCP_ALLOWED_DOCUMENTS="refund_policy.txt",
        MCP_MAX_ROWS="2"
    )) as client:

        matches = (await client.call(
            "search_documents",
            {
                "query": "customer retention discount",
                "top_k": 20,
                "min_similarity": -1
            }
        ))["documents"]

        assert {
            match["document_name"] for match in matches
        } == {"refund_policy.txt"}

        visible = matches[0]["document_id"]

        for document_id in range(1, 10):

            if document_id != visible:

                assert await error_code(
                    client,
                    "get_document",
                    {"document_id": document_id}
                ) == "NOT_FOUND"

        rows = await client.call(
            "execute_readonly_sql",
            {"query": "SELECT sale_id FROM enterprise.sales"}
        )

        assert rows["row_count"] == 2
        assert rows["truncated"] is True


@pytest.mark.asyncio
async def test_unavailable_database_and_clean_logs(
    monkeypatch, tmp_path
):

    log = tmp_path / "server.log"

    monkeypatch.setattr(mcp_client, "SERVER_LOG", log)

    # Nothing listens on port 1.

    async with open_client(parameters(
        AGENT_DATABASE_URL=(
            "postgresql+psycopg://someone:hunter2"
            "@127.0.0.1:1/nowhere"
        )
    )) as client:

        assert await error_code(
            client, "list_tables", {}
        ) == "DATABASE_UNAVAILABLE"

        # Document search uses another role and still works.

        await client.call(
            "search_documents",
            {"query": "confidential-question"}
        )

    content = log.read_text()

    assert "DATABASE_UNAVAILABLE" in content
    assert '"duration_ms"' in content

    for private in [
        "hunter2",
        "confidential-question",
        make_url(settings.AGENT_DATABASE_URL).password,
        make_url(settings.RESEARCH_DATABASE_URL).password
    ]:
        assert private not in content


def test_sync_client_recovers_after_the_server_dies():

    connection = MCPConnection()

    before = server_processes()

    try:

        assert connection.call("list_tables")

        for pid in server_processes() - before:
            os.kill(pid, signal.SIGKILL)

        assert connection.call("list_tables")

    finally:

        connection.close()

    assert server_processes() == before


def test_server_that_cannot_start():

    broken = server_parameters()

    broken.args = ["-c", "raise SystemExit(1)"]

    with pytest.raises(MCPToolError) as error:
        MCPConnection(broken).call("list_tables")

    assert error.value.code == "MCP_UNAVAILABLE"


@pytest.mark.asyncio
async def test_sync_client_works_inside_an_event_loop():

    connection = MCPConnection()

    try:

        assert asyncio.get_running_loop()

        assert connection.call("list_tables")["tables"]

    finally:

        connection.close()
