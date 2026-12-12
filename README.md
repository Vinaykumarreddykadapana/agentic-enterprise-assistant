## Retrieval-Augmented Generation

The enterprise assistant implements a local RAG
pipeline using Sentence Transformers, PostgreSQL,
pgvector and Ollama.

### Features

- TXT and PDF document ingestion
- Recursive document chunking
- 384-dimensional semantic embeddings
- Cosine similarity search
- HNSW vector indexing
- Source-grounded answer generation
- Restricted read-only database access
- Retrieval evaluation using Hit Rate, Recall and MRR
- Automated integration testing

## Multi-Agent Business Intelligence

The system implements five specialist components:

- Research Agent: enterprise RAG retrieval.
- SQL Agent: secure natural language-to-SQL.
- Analytics Agent: deterministic business KPI analysis.
- Reporting Agent: structured executive reporting.
- Validation Agent: metric and evidence verification.

### Security and Reliability

- SQL abstract syntax tree validation
- Approved table and function allowlists
- Read-only PostgreSQL credentials
- Query timeouts and result limits
- Structured Pydantic outputs
- Automated report validation
- PDF and Markdown report generation



## Agentic AI Orchestration

The enterprise assistant uses LangGraph to
coordinate multiple specialist AI agents.

### Features

- LLM-based autonomous task planning
- Supervisor-based agent orchestration
- Dynamic conditional routing
- Shared workflow state
- Secure natural language-to-SQL
- RAG-based enterprise policy retrieval
- Deterministic business analytics
- Automated report generation
- Evidence-based report validation
- Self-correction and bounded retries
- In-memory workflow checkpointing
- Execution logging and observability

### Architecture

![LangGraph Architecture](docs/langgraph_architecture.png)

### Run the Assistant

python -m workflows.run_agent

### Run Automated Tests

python -m pytest tests/ -v


## MCP Integration (Phase 6)

Agents no longer query PostgreSQL or pgvector directly.
They call tools on a local Model Context Protocol (MCP)
server, which owns the database access and its rules.

This decouples the agents from the backend. An agent knows a
tool name and its arguments, not a connection string, table
permission or distance metric. The same tools can be used by
any other MCP client.

```mermaid
flowchart LR
    Q[Question] --> SUP[Supervisor] --> DIS[Dispatcher]
    DIS --> SQL[SQL Agent]
    DIS --> ANA[Analytics Agent]
    DIS --> RES[Research node]
    SQL --> CLI[MCP client]
    ANA --> CLI
    RES --> CLI
    CLI <-->|stdio| SRV[MCP server]
    SRV -->|enterprise_agent role| BIZ[(Business tables)]
    SRV -->|enterprise_research role| VEC[(pgvector documents)]
    DIS --> REP[Reporting] --> VAL[Validation] --> FIN[Export]
    VAL -.->|rejected| REP
```

### Files

```text
mcp_server/
  server.py          Server and tool definitions
  models.py          Structured response types
  errors.py          Maps exceptions to safe errors
  smoke_test.py      Calls every tool once
tools/
  mcp_client.py      Async client and sync wrappers for agents
  schema_reader.py   Approved table and column metadata
  sql_validator.py   SQL policy (PostgreSQL parser)
  sql_executor.py    Read-only, time-limited, row-limited SQL
tests/
  test_mcp_security.py   SQL policy, role permissions, errors
  test_mcp_client.py     Retries and response checks (no server)
  test_mcp_server.py     Live server over stdio
  test_mcp_graph.py      LangGraph nodes calling MCP
```

### Tools

| Tool | Arguments | Returns |
|---|---|---|
| `list_tables` | none | Approved tables and views |
| `describe_table` | `table_name` | Columns, types and notes |
| `execute_readonly_sql` | `query` | `columns`, `records`, `row_count`, `truncated` |
| `search_documents` | `query`, `top_k` (1-20), `min_similarity`, `document_type` | Chunks with ID, source and cosine similarity (higher is closer) |
| `get_document` | `document_id` | One stored chunk and its source |

`document_id` identifies one stored chunk. Ingesting the
documents again assigns new IDs.

Every tool returns the same envelope:

```json
{
  "ok": false,
  "correlation_id": "06e8b5c6b06e4b52a942bfd8f8bad4d3",
  "data": null,
  "error": {
    "code": "SQL_REJECTED",
    "message": "Only SELECT queries are allowed",
    "retryable": false
  }
}
```

### Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # new checkouts only; then edit .env
docker compose up -d
```

The SQL role is created by `python -m database.security`.
The document role must be created once by an administrator:

```sql
CREATE ROLE enterprise_research LOGIN PASSWORD '<research-password>'
    NOSUPERUSER NOCREATEDB NOCREATEROLE;
GRANT CONNECT ON DATABASE enterprise_db TO enterprise_research;
GRANT USAGE ON SCHEMA enterprise TO enterprise_research;
GRANT SELECT ON enterprise.documents TO enterprise_research;
ALTER ROLE enterprise_research SET default_transaction_read_only = on;
ALTER ROLE enterprise_research SET statement_timeout = '10s';
```

| Variable | Default | Purpose |
|---|---|---|
| `AGENT_DATABASE_URL` | required | Read-only role for SQL tools |
| `RESEARCH_DATABASE_URL` | required | Read-only role for document tools |
| `MCP_TRANSPORT` | `stdio` | Only `stdio` is supported |
| `MCP_STARTUP_TIMEOUT` | `60` | Seconds to wait for the server |
| `MCP_CALL_TIMEOUT` | `60` | Seconds to wait for one call |
| `MCP_MAX_RETRIES` | `1` | Extra attempts after a transient failure |
| `MCP_MAX_ROWS` | `500` | Row limit for one query (maximum 500) |
| `MCP_ALLOWED_DOCUMENTS` | empty | Comma-separated document names; empty allows all |

### Run

The client starts and stops the server automatically.

```bash
python -m workflows.run_agent        # the assistant
python -m mcp_server.smoke_test      # call each tool once
python -m mcp_server.server          # server only, for another MCP client
```

Example questions:

- How many customers have a two year contract and have churned?
- What does our refund policy say about approval?
- Analyse customer churn, identify the highest churn contract
  type and recommend actions based on company retention policy.

After each run the assistant lists its MCP calls. The server
logs tool name, correlation ID, status, count and duration to
`logs/mcp_server.log`. It does not log queries or results.

### Security

Each layer works without the others:

1. **Database roles.** `enterprise_agent` can only read the
   approved tables. `enterprise_research` can only read
   documents. Neither can write.
2. **Role check.** SQL is refused if the configured role is
   able to write.
3. **SQL policy.** One `SELECT`, approved tables and functions
   only. Anything the parser does not understand is rejected.
4. **Limits.** Read-only transactions, a 10 second timeout and
   a row limit.
5. **Safe errors.** Clients get an error code and a fixed
   message, never database error text.
6. **Untrusted documents.** Document text is evidence only.
   The plan is fixed before any document is read.

### Graph behaviour

- The SQL Agent reads the schema with `list_tables` and
  `describe_table`, then runs its query.
- The Analytics Agent runs fixed KPI queries.
- The research node uses `search_documents`.
- Calls are recorded in the `tool_calls` state field without
  their arguments or results.
- Transient failures are retried by the client, then by the
  existing task recovery. A rejected query is sent back to the
  SQL Agent with the reason. If recovery fails, the run ends
  with status `failed` and the cause, and no report is made.
- Validation also checks that document evidence has a source
  and that SQL evidence came from an approved query.

### Test

```bash
python -m pytest tests/ -v                    # everything
python -m pytest tests/test_mcp_client.py -v  # no services needed
```

The other tests need PostgreSQL. `test_llm.py`,
`test_tool_calling.py` and `test_rag.py` also need Ollama.

### Troubleshooting

| Code | What to check |
|---|---|
| `MCP_UNAVAILABLE` | The server did not start. Read `logs/mcp_server.log`. |
| `DATABASE_UNAVAILABLE` | Run `docker compose up -d` and check the database URLs. |
| `UNSAFE_DATABASE_ROLE` | `AGENT_DATABASE_URL` must use `enterprise_agent`. |
| `SQL_REJECTED` | The query breaks the SQL policy. |
| `MCP_TIMEOUT` | The first document search loads the embedding model. Raise `MCP_CALL_TIMEOUT`. |

### Limitations

- Single-user local demo. There are no user accounts, so
  `MCP_ALLOWED_DOCUMENTS` applies to everyone.
- The SQL policy rejects some safe queries, such as `UNION`.
- Automated validation uses an LLM and can be wrong. Reports
  still need human review.
