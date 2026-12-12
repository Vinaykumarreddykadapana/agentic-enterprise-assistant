# Interview notes

## In one minute

> I built an assistant that answers business questions with a
> cited report. A LangGraph supervisor plans the work, and
> specialist agents collect evidence through an MCP server, so
> they never hold database credentials. Code checks the numbers
> and citations, and a person approves the exact draft before
> anything is exported. It runs locally, survives restarts, and
> has automated tests and an evaluation set.

## Demo (about five minutes)

1. As `alice`, ask the first example question in the README.
2. Open the evidence. Point out the SQL, the policy text and the
   model version.
3. Show that no download exists yet.
4. Restart the API. The draft is still waiting.
5. As `rita`, approve it. As `alice`, download the PDF.
6. Ask "What actions should we take for that segment?" to show
   conversation memory, and reject that draft.
7. Ask about the parental leave policy. The assistant says that it
   has no evidence.

## Questions to expect

**Why several agents?** Each has a small job, its own prompt and
its own checks. The cost is more model calls and more latency.
One agent would be better for simple lookups.

**RAG or tools?** RAG finds text in policies. Tools compute exact
answers from data. Asking a model to add up numbers from retrieved
text is the wrong use of either.

**What does MCP add?** A fixed contract between agents and data.
Permissions live in one place, and another MCP client could use
the same tools.

**Checkpoint or memory?** A checkpoint is the saved state of one
workflow, used to pause and resume. Memory is what the assistant
knows later: recent messages and preferences that the user saved.

**How is the SQL safe?** The database role cannot write. A parser
allows one `SELECT` on approved tables. Queries have time and row
limits. I found a hole in my own parser check: a CTE named
`pg_roles` let a query read the system catalogue. I fixed it and
added tests.

**How do you stop hallucinations?** You reduce and catch them. In
one test the model named the wrong support category, and the LLM
reviewer approved it, because the evidence was sorted by another
column. I moved that ranking into code. My lesson: anything that
can be calculated should not be left to the model.

**Can you trust your evaluation?** Only partly. One run scored 12
of 12, but when I read the answers, one said "36.44% of unresolved
tickets". That number was really the average hours to resolve a
ticket; the share was 17.26%. The check only asked whether the
number existed in the evidence. I added a check on units, and now
calculate the share in code. Read the outputs, not only the score.

**What if two reviewers click at once?** A PostgreSQL advisory
lock allows one at a time, and a request can be decided once. The
test uses four simultaneous approvals and expects one export.

**What would you change for production?** Company sign-in, a hosted
model, shared rate limits, TLS and monitoring. See the
[Azure plan](azure-deployment.md).

## Resume bullets

Only use numbers that you can reproduce from this repository.

- Built a multi-agent assistant with LangGraph, MCP, PostgreSQL
  and pgvector that turns business questions into cited reports,
  with code-based validation and human approval.
- Designed layered SQL safety: least-privilege roles, a parser
  allowlist, and time and row limits, with adversarial tests.
- Added durable workflows with PostgreSQL checkpoints, digest-bound
  approvals, crash recovery and an append-only audit log.
- Trained and served a churn model (ROC-AUC 0.84 on held-out
  customers) with versioned predictions and a drift check.
- Delivered a FastAPI and Streamlit application with Docker, a CI
  workflow and a repeatable evaluation set.

Do not claim a live Databricks connection, a cloud deployment or
production use. Those were not done.
