# Implementation status

A phase is **complete** only if its checks were run here.
Last updated: 2026-12-12.

| Phase | Status | Evidence |
|---|---|---|
| 1 Environment and LLM | Complete | `test_llm.py`, `test_tool_calling.py` against Ollama `qwen2.5:7b` |
| 2 PostgreSQL data | Complete | `database.validate_data`: 9/9 checks |
| 3 RAG and pgvector | Complete | `test_rag.py`; see threshold note |
| 4 Specialist agents | Complete | `test_sql_agent.py`, `test_analytics_agent.py`, `test_validation_agent.py` |
| 5 LangGraph | Complete | `test_graph.py`, `test_supervisor.py` |
| 6 MCP | Complete | `test_mcp_*.py`, including a live stdio server |
| 7 Memory, approval, security | Complete | `test_persistence.py`; live multi-turn run with restart |
| 8 Churn and sentiment models | Complete locally; live Databricks blocked | `test_ml.py`; live churn report matched the database |
| 9 FastAPI and Streamlit | Complete | `test_api.py`; live run through the API and in a browser |
| 10 Evaluation | Complete | 12 of 12 workflow cases; `evaluation/results.json` |
| 11 Docker and CI | Docker complete; CI not yet run on GitHub | Live run in containers; CI steps rehearsed locally |
| 12 Portfolio | Complete; Azure is a plan only | README, runbook, Azure plan, interview notes, real screenshot |

## Phase 7 notes

- Threads, messages, runs, approvals, memories, audit entries
  and LangGraph checkpoints live in `enterprise_memory`. Its
  role cannot connect to the business database, change the
  audit log or edit user accounts.
- Verified: restart and resume, approve, reject, stale digest,
  replay, four simultaneous approvals (one export), draft and
  chart tampering, recovery after a crash, access by another
  user, memory isolation.
- A live follow-up, "What does company policy recommend for that
  segment?", was resolved to month-to-month customers.

## Phase 9 notes

Checked in the Docker containers with the real model: sign-in,
one user cannot read or download another's report, only a reviewer
can approve, a changed digest is refused, a draft survives an API
restart, a second decision is refused, and the owner downloads the
PDF. The same journey was completed in a browser.

## Phase 10 notes

- Reading the answers found problems that the scores missed: a
  duration reported as a percentage, a customer ID called a
  contract, and a follow-up that was narrowed by mistake. Each now
  has a check in code and a test.
- A live follow-up, "What actions should we take for that
  segment?", succeeded in 5 of 5 attempts after these fixes.
- Remaining weakness: the model sometimes uses causal wording, such
  as "contract type impacts retention". The data shows only an
  association, so a reviewer should look for this.

## Phase 11 notes

- The backend container runs as a normal user and has no
  administrator or ingestion credentials. The interface has no
  secrets and cannot reach the database.
- The CI steps were run locally against an empty database with
  sample data: 165 of 166 tests passed. One test timed out while
  the laptop was overloaded and passed when repeated. The Python
  dependencies were not reinstalled in that rehearsal.
- Full suite on the final code: 180 passed.
- **Not done:** the workflow has not run on GitHub, and nothing is
  deployed to Azure.

## Document search threshold

`0.4` was checked against 14 policy questions and 10 unrelated
ones. Unrelated questions scored at most 0.31. Two of the 14
related questions scored below 0.4 because of their wording, so
the planner now names the policy it needs. If nothing matches,
the run ends with `NO_EVIDENCE` instead of guessing.

## Phase 8 notes

- Churn predictions come from a scikit-learn model trained on this
  machine. MLflow is not used: each prediction stores a version
  derived from the trained model.
- Metrics on 1,409 held-out customers are in
  `churn-model-metrics.json`.
- **Blocked:** Databricks. No workspace credentials are
  configured, so the sentiment endpoint and the churn export were
  tested with simulated responses only. Without credentials the
  assistant reports `PREDICTION_UNAVAILABLE`.
