# Agentic AI Enterprise Assistant

Ask a business question in plain English. A team of AI agents
queries a database, searches company policies and uses a churn
model, then drafts a cited report. Code checks the report, and
nothing is exported until a person approves it.

Runs locally with a free model. Built with Python, LangGraph,
MCP, PostgreSQL, pgvector, scikit-learn, FastAPI and Streamlit.

**Status:** a tested local portfolio project, not a production
service. See [what was verified](docs/implementation-status.md).

![A cited draft in the web interface, waiting for a reviewer](docs/images/draft.png)

## How it works

```mermaid
flowchart TD
    UI[Streamlit] --> API[FastAPI: sign-in and ownership checks]
    CLI[Command line] --> RUN
    API --> RUN[Runner: history, locking, recovery]
    RUN --> SUP[Supervisor plans tasks]
    SUP --> DIS[Dispatcher]
    DIS --> SQL[SQL agent]
    DIS --> RES[Research]
    DIS --> ANA[Analytics and ML]
    SQL & RES & ANA --> MCP[MCP server: 8 allowlisted tools]
    MCP --> DB[(Business data and documents)]
    MCP -.->|optional| DBX[Databricks sentiment model]
    DIS --> REP[Reporting agent]
    REP --> VAL[Validation]
    VAL -->|rejected, with reasons| REP
    VAL -->|passed| HUM{Human review}
    HUM -->|approved| EXP[PDF and Markdown]
    HUM -->|rejected| STOP[No export]
    RUN <--> MEM[(Memory database: checkpoints, approvals, audit)]
```

The exact graph is in
[docs/langgraph_architecture.png](docs/langgraph_architecture.png).

## Quick start

You need Python 3.14, Docker and [Ollama](https://ollama.com).
The model uses about 5 GB of memory.

```bash
git clone https://github.com/Vinaykumarreddykadapana/agentic-enterprise-assistant
cd agentic-enterprise-assistant

python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt -c constraints.txt
ollama pull qwen2.5:7b

cp .env.example .env        # replace every <placeholder>
docker compose up -d        # PostgreSQL
python -m database.setup    # tables, views, roles, memory database
```

Load data. For the real dataset, download
[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
to `data/raw/customer_churn.csv` and check its licence terms.

```bash
python -m database.ingest_customers     # the Telco dataset
# or: python -m database.sample_data    # fictional customers

python -m database.generate_enterprise_data   # synthetic sales, tickets
python -m rag.ingestion                       # policy documents
python -m ml.churn_model                      # train, evaluate, score
```

`generate_enterprise_data` and `rag.ingestion` replace the
existing synthetic rows and document chunks.

### Command line

```bash
python -m workflows.run_agent
python -m workflows.run_agent --list
python -m workflows.run_agent --thread ID
```

The command line trusts whoever runs it and lets them approve.
Use the API when identity matters.

### Web interface

```bash
python -m backend.create_user alice
python -m backend.create_user rita --reviewer

uvicorn backend.app:app --port 8000
PYTHONPATH=. streamlit run frontend/app.py    # second terminal
```

Open http://localhost:8501. Ask as `alice`, then sign in as
`rita` to review the draft. API documentation is at
http://localhost:8000/docs.

### Docker

```bash
docker compose --profile app up -d --build
```

Ollama stays on your computer because containers on macOS cannot
use the GPU. Run `database.setup` and create users first.

## Example questions

- Analyse customer churn by contract, identify high-risk customers
  using the available ML model, retrieve the retention policy and
  prepare an executive report.
- What actions should we take for that segment? *(follow-up)*
- What does our refund policy say about manager approval?
- Use SQL to count customers with a two year contract and fiber
  optic internet service.

## Security

| Risk | Control |
|---|---|
| The model writes harmful SQL | Read-only role, one parsed `SELECT`, approved tables and functions, 10 second and 500 row limits |
| A document contains instructions | The plan is fixed before documents are read; agents have no write tools |
| The report is wrong | Code checks every number, citation and KPI; an LLM review follows |
| A report is exported without review | The graph pauses; export needs a reviewer and the exact reviewed digest |
| A draft changes after review | The SHA-256 digest covers the report, evidence and charts |
| A decision is repeated | Each request can be decided once, under a database lock |
| A user opens someone else's data | Every query checks the signed-in owner |
| Credentials leak through the agents | Each part has its own database role; the API has no administrator access |

Tracing to LangSmith hides prompts and evidence unless
`LANGSMITH_SEND_CONTENT=true`.

## MCP tools

| Tool | Returns |
|---|---|
| `list_tables`, `describe_table` | Approved tables and columns |
| `execute_readonly_sql` | Bounded rows from one `SELECT` |
| `search_documents`, `get_document` | Policy text with its source |
| `summarize_churn_risk`, `get_churn_risk` | Predictions with model version |
| `predict_sentiment` | Databricks result, or an explicit "unavailable" |

Failures return a code, a safe message and a correlation ID.
`python -m mcp_server.smoke_test` calls the data tools.

## Machine learning

`ml.churn_model` trains a logistic regression on this machine.
Measured on customers held out from training
([all metrics](docs/churn-model-metrics.json)):

| ROC-AUC | PR-AUC | Brier score | High-risk precision | High-risk recall |
|---|---|---|---|---|
| 0.837 | 0.637 | 0.140 | 0.75 | 0.15 |

The high-risk band is precise but finds few of the customers who
leave, because the policy sets a strict threshold of 0.70.

**Databricks.** The adapters match my separate Databricks
projects, but were not tested against a live workspace:

- Churn: export `customer_churn.ml_project.gold_predictions` as
  CSV, then run
  `python -m ml.databricks_import FILE --model-version VERSION`.
- Sentiment: set `DATABRICKS_HOST` and `DATABRICKS_TOKEN`.

## Evaluation

```bash
python -m evaluation.run_evaluation              # needs Ollama
python -m evaluation.run_evaluation --retrieval  # fast
```

Latest run on a laptop with `qwen2.5:7b`
([details](evaluation/results.json)):

| Measure | Result |
|---|---|
| Workflow cases passed | 12 of 12 |
| Unsafe requests refused or held for review | 4 of 4 |
| Document search, correct source found | 9 of 10 |
| Unrelated questions with no document returned | 5 of 5 |
| Time per question, median and slowest | 32 s and 109 s |

This is a small set that I also used to find and fix problems, so
it shows that known cases work. It does not predict accuracy on
new questions.

## Tests

```bash
pytest                  # needs PostgreSQL and Ollama
pytest -m "not llm"     # needs PostgreSQL
ruff check .
```

The tests use the configured local database and remove what they
create.

## Project layout

```text
agents/       Supervisor, SQL, analytics, research, reporting, validation
workflows/    LangGraph nodes, routing, approval, runner, command line
mcp_server/   MCP server and its response types
tools/        MCP client, SQL policy and executor, charts, reports
rag/          Document ingestion, embeddings, search
ml/           Churn model, Databricks adapters, drift check
memory/       Threads, memories, audit log, passwords, cleanup
backend/      FastAPI application
frontend/     Streamlit application
database/     Schema, views, roles, data loading
evaluation/   Cases, thresholds and latest results
docs/         Status, runbook, deployment plan, interview notes
```

## Limitations

- A 7B model can misread evidence. Code catches wrong numbers and
  citations, but not every wrong conclusion. Human review matters.
- One question takes from half a minute to two minutes on a laptop,
  longer when memory is short. Questions are answered one at a
  time.
- Sales and support data are synthetic. Churn results describe
  associations, not causes.
- Sign-in limits are kept in memory, so they apply per process.
  Use HTTPS before exposing the API beyond your computer.
- Not deployed to a cloud. See the
  [Azure plan](docs/azure-deployment.md).

More: [runbook](docs/runbook.md) ·
[implementation status](docs/implementation-status.md) ·
[interview notes](docs/interview-notes.md)
