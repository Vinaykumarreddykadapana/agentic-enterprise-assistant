"""
Client for the local enterprise MCP server.

open_client() is the asynchronous API. The functions at the
end of the module are the synchronous API used by the agents.
They share one server process, which is started on first use
and stopped when the application exits.
"""

import asyncio
import atexit
import contextlib
import os
import sys
import threading
import time

from concurrent.futures import CancelledError
from contextvars import ContextVar
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import anyio

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import (
    get_default_environment,
    stdio_client
)
from mcp.shared.exceptions import McpError

from config.settings import settings


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SERVER_LOG = PROJECT_ROOT / "logs" / "mcp_server.log"

REQUEST_TIMEOUT = 408

RETRY_DELAY_SECONDS = 0.5


# The SDK does not pass the parent environment to the server.
# Forward only what the server needs: no administrator
# database URL and no LLM provider keys.

FORWARDED_ENVIRONMENT = (
    "AGENT_DATABASE_URL",
    "RESEARCH_DATABASE_URL",
    "DATABASE_HOST",
    "MCP_TRANSPORT",
    "MCP_MAX_ROWS",
    "MCP_ALLOWED_DOCUMENTS",
    "DATABRICKS_HOST",
    "DATABRICKS_TOKEN",
    "SENTIMENT_ENDPOINT",
    "HF_HOME",
    "HF_HUB_OFFLINE",
    "HF_TOKEN",
    "SSL_CERT_FILE"
)


class MCPToolError(RuntimeError):

    """A failed tool call, described without sensitive data."""

    def __init__(
        self,
        code,
        message,
        retryable=False,
        correlation_id=None
    ):

        super().__init__(message)

        self.code = code
        self.retryable = retryable
        self.correlation_id = correlation_id


def unavailable(correlation_id=None):

    return MCPToolError(
        "MCP_UNAVAILABLE",
        "The MCP server is unavailable",
        retryable=True,
        correlation_id=correlation_id
    )


def server_parameters():

    environment = get_default_environment()

    environment.update({
        name: os.environ[name]
        for name in FORWARDED_ENVIRONMENT
        if name in os.environ
    })

    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        cwd=PROJECT_ROOT,
        env=environment
    )


def parse_result(result, correlation_id):

    """Check the response envelope and return its data."""

    if result.isError:

        # FastMCP reports rejected arguments this way. Its
        # message repeats the input, so do not pass it on.

        raise MCPToolError(
            "INVALID_ARGUMENT",
            "The tool rejected its arguments",
            correlation_id=correlation_id
        )

    response = result.structuredContent

    if isinstance(response, dict):

        data = response.get("data")
        error = response.get("error")

        if response.get("ok") is True and isinstance(data, dict):

            return data

        if (
            response.get("ok") is False
            and isinstance(error, dict)
            and {"code", "message", "retryable"} <= error.keys()
        ):

            raise MCPToolError(
                error["code"],
                error["message"],
                error["retryable"],
                correlation_id
            )

    raise MCPToolError(
        "MALFORMED_RESPONSE",
        "The tool returned an unexpected response",
        correlation_id=correlation_id
    )


class MCPClient:

    """One initialised session."""

    def __init__(self, session):

        self.session = session

    async def list_tools(self):

        result = await self.session.list_tools()

        return [tool.name for tool in result.tools]

    async def call(
        self,
        tool,
        arguments=None,
        correlation_id=None,
        timeout=None
    ):

        correlation_id = correlation_id or uuid4().hex

        try:

            result = await self.session.call_tool(
                tool,
                arguments or {},
                read_timeout_seconds=timedelta(
                    seconds=timeout or settings.MCP_CALL_TIMEOUT
                ),
                meta={"correlation_id": correlation_id}
            )

        except McpError as error:

            if error.error.code == REQUEST_TIMEOUT:

                # Not retried: the server may still be busy.

                raise MCPToolError(
                    "MCP_TIMEOUT",
                    "The tool call timed out",
                    correlation_id=correlation_id
                ) from error

            raise unavailable(correlation_id) from error

        except (
            anyio.ClosedResourceError,
            anyio.BrokenResourceError
        ) as error:

            raise unavailable(correlation_id) from error

        except RuntimeError as error:

            # The SDK found output that breaks the tool schema.

            raise MCPToolError(
                "MALFORMED_RESPONSE",
                "The tool returned an unexpected response",
                correlation_id=correlation_id
            ) from error

        return parse_result(result, correlation_id)


@contextlib.asynccontextmanager
async def open_client(parameters=None):

    """Start a server, initialise a session and clean up."""

    SERVER_LOG.parent.mkdir(exist_ok=True)

    with SERVER_LOG.open("a", encoding="utf-8") as log:

        async with stdio_client(
            parameters or server_parameters(),
            errlog=log
        ) as (read, write):

            async with ClientSession(read, write) as session:

                with anyio.fail_after(
                    settings.MCP_STARTUP_TIMEOUT
                ):
                    await session.initialize()

                yield MCPClient(session)


class MCPConnection:

    """
    Keep one session open for synchronous callers.

    The session lives in a background thread with its own event
    loop, so calls work whether or not the caller has a loop.
    """

    def __init__(self, parameters=None):

        self._parameters = parameters
        self._lock = threading.Lock()
        self._thread = None
        self._loop = None
        self._client = None
        self._stop = None

    async def _serve(self, ready):

        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()

        try:

            async with open_client(self._parameters) as client:

                self._client = client

                ready.set()

                await self._stop.wait()

        finally:

            self._client = None

            ready.set()

    def _run(self, ready):

        # Startup and shutdown failures reach callers as a
        # missing client. Details are in the server log.

        with contextlib.suppress(Exception):

            asyncio.run(self._serve(ready))

    def _connect(self):

        with self._lock:

            if self._client is None:

                self._shut_down()

                ready = threading.Event()

                self._thread = threading.Thread(
                    target=self._run,
                    args=(ready,),
                    name="mcp-client",
                    daemon=True
                )

                self._thread.start()

                ready.wait(settings.MCP_STARTUP_TIMEOUT + 10)

            client = self._client

            if client is None:
                raise unavailable()

            return client, self._loop

    def _shut_down(self):

        thread = self._thread

        if thread and thread.is_alive() and self._stop:

            with contextlib.suppress(RuntimeError):

                self._loop.call_soon_threadsafe(
                    self._stop.set
                )

            thread.join(timeout=10)

        self._thread = None
        self._client = None

    def close(self):

        with self._lock:

            self._shut_down()

    def _call_once(self, tool, arguments, correlation_id):

        client, loop = self._connect()

        coroutine = client.call(tool, arguments, correlation_id)

        try:

            future = asyncio.run_coroutine_threadsafe(
                coroutine, loop
            )

        except RuntimeError as error:

            # The session ended after _connect() returned.

            coroutine.close()

            raise unavailable() from error

        try:

            return future.result()

        except CancelledError as error:

            raise unavailable() from error

    def call(self, tool, arguments=None):

        """
        Call a tool and record the call.

        Every tool is an idempotent read, so a transient
        failure is retried, up to MCP_MAX_RETRIES times.
        """

        correlation_id = uuid4().hex

        start = time.perf_counter()

        record = {
            "tool": tool,
            "correlation_id": correlation_id,
            "attempts": 0
        }

        try:

            while True:

                record["attempts"] += 1

                try:

                    data = self._call_once(
                        tool, arguments, correlation_id
                    )

                    record["status"] = "ok"

                    return data

                except MCPToolError as error:

                    error.correlation_id = correlation_id

                    record["status"] = "error"
                    record["code"] = error.code

                    if error.code == "MCP_UNAVAILABLE":

                        # Start a new server next time.

                        self.close()

                    if (
                        not error.retryable
                        or record["attempts"]
                        > settings.MCP_MAX_RETRIES
                    ):
                        raise

                    time.sleep(RETRY_DELAY_SECONDS)

        finally:

            if record.get("status") == "ok":
                record.pop("code", None)

            record["duration_ms"] = round(
                (time.perf_counter() - start) * 1000
            )

            calls = _recorder.get()

            if calls is not None:
                calls.append(record)


_recorder: ContextVar[list | None] = ContextVar(
    "mcp_calls", default=None
)


@contextlib.contextmanager
def record_calls():

    """Collect metadata, never payloads, of calls in a block."""

    calls = []

    token = _recorder.set(calls)

    try:

        yield calls

    finally:

        _recorder.reset(token)


connection = MCPConnection()

atexit.register(connection.close)


def list_tables() -> list[dict]:

    return connection.call("list_tables")["tables"]


def describe_table(table_name: str) -> dict:

    return connection.call(
        "describe_table",
        {"table_name": table_name}
    )


def execute_sql(query: str) -> dict:

    return connection.call(
        "execute_readonly_sql",
        {"query": query}
    )


def search_documents(
    query: str,
    top_k: int = 5,
    min_similarity: float = 0.25,
    document_type: str | None = None
) -> list[dict]:

    return connection.call(
        "search_documents",
        {
            "query": query,
            "top_k": top_k,
            "min_similarity": min_similarity,
            "document_type": document_type
        }
    )["documents"]


def get_document(document_id: int) -> dict:

    return connection.call(
        "get_document",
        {"document_id": document_id}
    )


def summarize_churn_risk(limit: int = 10) -> dict:

    return connection.call(
        "summarize_churn_risk", {"limit": limit}
    )


def get_churn_risk(customer_id: str) -> dict:

    return connection.call(
        "get_churn_risk", {"customer_id": customer_id}
    )


def predict_sentiment(text: str) -> dict:

    return connection.call("predict_sentiment", {"text": text})
