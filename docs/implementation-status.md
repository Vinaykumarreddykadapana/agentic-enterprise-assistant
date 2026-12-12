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
| 8 Databricks and MLflow | Not started | |
| 9 FastAPI and Streamlit | Not started | |
| 10 Evaluation | Not started | |
| 11 Docker and CI | Not started | |
| 12 Portfolio | Not started | |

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

## Document search threshold

`0.4` was checked against 14 policy questions and 10 unrelated
ones. Unrelated questions scored at most 0.31. Two of the 14
related questions scored below 0.4 because of their wording, so
the planner now names the policy it needs. If nothing matches,
the run ends with `NO_EVIDENCE` instead of guessing.
