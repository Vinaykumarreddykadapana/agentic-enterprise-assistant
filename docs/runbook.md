# Runbook

Start with `curl http://localhost:8000/ready`. It shows which
service is unavailable.

| Symptom | Cause | Action |
|---|---|---|
| `business_database` unavailable | PostgreSQL stopped or wrong password | `docker compose up -d`, check the URLs in `.env` |
| `memory_database` unavailable | Not set up | `python -m memory.setup` |
| `language_model` unavailable | Ollama stopped | `ollama serve`, then `ollama list` |
| `MCP_UNAVAILABLE` | The MCP server did not start | Read `logs/mcp_server.log` |
| `MCP_TIMEOUT` | Slow first document search | Try again, or raise `MCP_CALL_TIMEOUT` |
| `UNSAFE_DATABASE_ROLE` | SQL tools have a role that can write | Point `AGENT_DATABASE_URL` at `enterprise_agent` |
| `NO_EVIDENCE` | No policy matches the question | Expected. Add the document if it should exist |
| `PREDICTION_UNAVAILABLE` | No predictions, or Databricks not configured | `python -m ml.churn_model` |
| "Finish the current question first" | A draft awaits review | Approve or reject it |
| Run stays on "Working on it" | The process stopped | Restart the API. It continues unfinished runs |

## Trace one question

1. The API logs an `X-Request-ID` for every request.
2. `workflow_runs.result` in the memory database holds the plan,
   tool calls and execution log.
3. Each tool call has a `correlation_id`, which also appears in
   `logs/mcp_server.log`.
4. `audit_logs` shows who decided what, and when.

## Routine tasks

```bash
python -m ml.churn_model                  # retrain and rescore
python -m ml.monitoring                   # check for data drift
python -m evaluation.run_evaluation       # after changing a prompt or model
python -m memory.cleanup --days 90        # delete old conversations
python -m backend.create_user NAME --disable
```

Back up both databases:

```bash
docker exec enterprise_postgres pg_dump -U enterprise_user -Fc enterprise_db > enterprise.dump
docker exec enterprise_postgres pg_dump -U enterprise_user -Fc enterprise_memory > memory.dump
```

## Change a password

Change the value in `.env`, then run `python -m database.setup`
for an application role. For the administrator, run `ALTER ROLE`
first, because setup signs in with the new password. Changing
`JWT_SECRET` signs everyone out.
