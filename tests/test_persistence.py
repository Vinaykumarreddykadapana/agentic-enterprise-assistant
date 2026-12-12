"""
Memory, approval and recovery with the real memory database.

Only the language model and the specialist agents are replaced.
"""

import subprocess
import sys
import threading

from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import psycopg
import pytest

from langchain_core.runnables import RunnableLambda
from psycopg import sql
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError

from config.settings import settings

from memory import (
    context_manager,
    conversation,
    persistent_memory
)
from memory.connection import execute, fetch_all, get_pool
from memory.security import (
    ConflictError,
    ForbiddenError,
    Identity,
    NotFoundError
)

from workflows import nodes, runner


@pytest.fixture
def people():

    """Two users and a reviewer, removed after the test."""

    tag = uuid4().hex[:8]

    result = {
        "alice": Identity(f"test-alice-{tag}"),
        "bob": Identity(f"test-bob-{tag}"),
        "rita": Identity(f"test-rita-{tag}", is_reviewer=True)
    }

    yield result

    ids = [person.user_id for person in result.values()]

    threads = [
        row["thread_id"] for row in fetch_all(
            "SELECT thread_id::text FROM conversation_threads "
            "WHERE user_id = ANY(%s)", (ids,)
        )
    ]

    for thread_id in threads:
        runner.get_graph().checkpointer.delete_thread(thread_id)

    execute(
        "DELETE FROM conversation_threads WHERE user_id = ANY(%s)",
        (ids,)
    )

    execute(
        "DELETE FROM user_memories WHERE user_id = ANY(%s)", (ids,)
    )


@pytest.fixture
def workflow(monkeypatch, tmp_path):

    """Replace the agents; keep the graph and the database."""

    plan = [{
        "task_id": "T1",
        "agent": "research",
        "instruction": "Find the policy",
        "analysis_type": "none",
        "status": "pending",
        "attempts": 0
    }]

    monkeypatch.setattr(
        nodes.SupervisorAgent, "run",
        lambda self, question: {
            "supported": True,
            "reason": "",
            "plan": [dict(task) for task in plan]
        }
    )

    monkeypatch.setattr(
        nodes, "search_documents",
        lambda query, **_: [{
            "document_id": 1,
            "document_name": "policy.txt",
            "content": "Discounts need manager approval.",
            "chunk_index": 0
        }]
    )

    monkeypatch.setattr(
        nodes.ReportingAgent, "run",
        lambda self, question, **_: {
            "title": "Report",
            "executive_summary": f"About: {question} [S1].",
            "key_findings": ["Managers approve [S1]."],
            "recommendations": ["Ask a manager [S1]."],
            "limitations": [],
            "citations": ["S1"]
        }
    )

    monkeypatch.setattr(
        nodes.ValidationAgent, "run",
        lambda self, report, evidence: {"approved": True}
    )

    monkeypatch.setattr(
        runner, "resolve_question",
        lambda question, history: question
    )

    monkeypatch.setattr(
        "tools.report_generator.REPORT_DIRECTORY", tmp_path
    )

    return tmp_path


def ask(person, question="What is the policy?", thread_id=None):

    thread_id = thread_id or conversation.create_thread(
        person.user_id
    )

    run_id, _ = runner.create_run(person, thread_id, question)

    runner.execute_run(person, run_id)

    return runner.get_run(person, run_id)


def audit_outcomes(request_id):

    return [
        row["outcome"] for row in fetch_all(
            "SELECT outcome FROM audit_logs "
            "WHERE request_id = %s ORDER BY audit_id",
            (request_id,)
        )
    ]


# --------------------------------------------------
# APPROVAL
# --------------------------------------------------

def test_nothing_is_exported_before_approval(people, workflow):

    run = ask(people["alice"])

    assert run["status"] == "awaiting_approval"
    assert list(workflow.iterdir()) == []

    with pytest.raises(NotFoundError):
        runner.approved_files(people["alice"], run["request_id"])

    assert runner.decide(
        people["rita"], run["request_id"], run["digest"], "approved"
    ) == "completed"

    files = runner.approved_files(
        people["alice"], run["request_id"]
    )

    content = Path(files["markdown_path"]).read_text()

    assert f"Approved by {people['rita'].user_id}" in content
    assert Path(files["pdf_path"]).read_bytes()[:4] == b"%PDF"
    assert len(list(workflow.iterdir())) == 2

    assert audit_outcomes(run["request_id"]) == [
        "awaiting_approval", "approved", "completed"
    ]


def test_rejection_exports_nothing(people, workflow):

    run = ask(people["alice"])

    assert runner.decide(
        people["rita"], run["request_id"], run["digest"],
        "rejected", "Needs more detail"
    ) == "rejected"

    assert list(workflow.iterdir()) == []

    run = runner.get_run(people["alice"], run["run_id"])

    assert run["approval_status"] == "rejected"
    assert run["reason"] == "Needs more detail"


def test_only_a_reviewer_can_decide(people, workflow):

    run = ask(people["alice"])

    for person in (people["alice"], people["bob"]):

        with pytest.raises(ForbiddenError):

            runner.decide(
                person, run["request_id"], run["digest"], "approved"
            )

        with pytest.raises(ForbiddenError):
            runner.pending_approvals(person)

    assert list(workflow.iterdir()) == []


def test_wrong_digest_and_replay_are_refused(people, workflow):

    run = ask(people["alice"])

    request = run["request_id"]

    with pytest.raises(ConflictError, match="not the current"):
        runner.decide(people["rita"], request, "0" * 64, "approved")

    runner.decide(
        people["rita"], request, run["digest"], "approved"
    )

    for decision in ("approved", "rejected"):

        with pytest.raises(ConflictError, match="already"):

            runner.decide(
                people["rita"], request, run["digest"], decision
            )

    assert len(list(workflow.iterdir())) == 2
    assert "stale" in audit_outcomes(request)
    assert "replayed" in audit_outcomes(request)


def test_changed_draft_is_not_exported(people, workflow):

    run = ask(people["alice"])

    graph = runner.get_graph()
    config = runner.graph_config(run["thread_id"])

    report = graph.get_state(config).values["report"]

    # Change the saved draft but keep its approval request.

    graph.update_state(
        config,
        {"report": {**report, "executive_summary": "Altered [S1]."}},
        as_node="prepare_approval"
    )

    graph.invoke(None, config)

    assert runner.decide(
        people["rita"], run["request_id"], run["digest"], "approved"
    ) == "failed"

    assert list(workflow.iterdir()) == []


def test_changed_chart_changes_the_digest(tmp_path):

    from workflows.approval import keep_chart, report_digest

    chart = tmp_path / "churn.png"
    chart.write_bytes(b"first")

    kept = keep_chart(chart)

    state = {
        "question": "q", "report": {}, "validation": {},
        "evidence": {}, "charts": [kept]
    }

    digest = report_digest(state)

    # Another run reuses the original name without effect.

    chart.write_bytes(b"second")
    assert report_digest(state) == digest

    Path(kept).write_bytes(b"tampered")
    assert report_digest(state) != digest


def test_concurrent_approvals_export_once(people, workflow):

    run = ask(people["alice"])

    results = []

    barrier = threading.Barrier(4)

    def approve():

        barrier.wait()

        try:

            results.append(runner.decide(
                people["rita"], run["request_id"],
                run["digest"], "approved"
            ))

        except ConflictError:

            results.append("conflict")

    threads = [
        threading.Thread(target=approve) for _ in range(4)
    ]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

    assert sorted(results) == ["completed"] + ["conflict"] * 3
    assert audit_outcomes(run["request_id"]).count("completed") == 1


def test_thread_lock(monkeypatch):

    thread_id = str(uuid4())

    waited = []

    def wait_for_lock():

        with runner.thread_lock(thread_id):
            waited.append("acquired")

    with runner.thread_lock(thread_id):

        waiting = threading.Thread(target=wait_for_lock)
        waiting.start()

        waiting.join(timeout=0.3)

        assert waited == []

    waiting.join(timeout=5)

    assert waited == ["acquired"]

    monkeypatch.setattr(runner, "LOCK_WAIT_SECONDS", 0.1)

    with runner.thread_lock(thread_id):

        with pytest.raises(ConflictError, match="busy"):
            wait_for_lock()


# --------------------------------------------------
# RESTART AND RECOVERY
# --------------------------------------------------

def test_approval_survives_a_restart(people, workflow):

    run = ask(people["alice"])

    # A new interpreter shares nothing but the database.

    script = """
import sys
from pathlib import Path
import tools.report_generator as reports
from memory.security import Identity
from workflows import runner
reports.REPORT_DIRECTORY = Path(sys.argv[4])
print("RESULT", runner.decide(
    Identity(sys.argv[1], True), sys.argv[2], sys.argv[3], "approved"
))
"""

    output = subprocess.run(
        [
            sys.executable, "-c", script,
            people["rita"].user_id, run["request_id"],
            run["digest"], str(workflow)
        ],
        capture_output=True, text=True, timeout=120
    )

    assert "RESULT completed" in output.stdout, output.stderr
    assert len(list(workflow.iterdir())) == 2


def test_recovery_after_a_crash_before_export(
    people, workflow, monkeypatch
):

    run = ask(people["alice"])

    # The decision is saved, then the process dies.

    def crash(*_):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:

        patch.setattr(runner, "advance", crash)

        with pytest.raises(KeyboardInterrupt):

            runner.decide(
                people["rita"], run["request_id"],
                run["digest"], "approved"
            )

    assert list(workflow.iterdir()) == []

    assert runner.recover_run(
        people["alice"], run["run_id"]
    ) == "completed"

    assert len(list(workflow.iterdir())) == 2


def test_recovery_never_approves_by_itself(people, workflow):

    run = ask(people["alice"])

    # The process died after pausing but before saving that fact.

    execute(
        "DELETE FROM approvals WHERE run_id = %s", (run["run_id"],)
    )

    runner.set_status(run["run_id"], "running")

    assert runner.recover_run(
        people["alice"], run["run_id"]
    ) == "awaiting_approval"

    assert list(workflow.iterdir()) == []

    with pytest.raises(ConflictError, match="not interrupted"):
        runner.recover_run(people["alice"], run["run_id"])


def test_unexpected_error_is_recorded(
    people, workflow, monkeypatch
):

    def fail(*_):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(runner, "relevant_memories", fail)

    thread_id = conversation.create_thread(people["alice"].user_id)

    run_id, _ = runner.create_run(people["alice"], thread_id, "Hi")

    with pytest.raises(RuntimeError):
        runner.execute_run(people["alice"], run_id)

    run = runner.get_run(people["alice"], run_id)

    assert run["status"] == "failed"
    assert "secret" not in str(run["result"])


# --------------------------------------------------
# CONVERSATIONS
# --------------------------------------------------

def test_second_question_starts_with_a_clean_state(
    people, workflow
):

    first = ask(people["alice"], "First question")

    with pytest.raises(ConflictError, match="current question"):

        runner.create_run(
            people["alice"], first["thread_id"], "Too early"
        )

    runner.decide(
        people["rita"], first["request_id"],
        first["digest"], "approved"
    )

    second = ask(
        people["alice"], "Second question", first["thread_id"]
    )

    assert second["request_id"] != first["request_id"]
    assert list(second["result"]["evidence"]) == ["S1"]
    assert len(second["result"]["tool_calls"]) == 0
    assert "Second" in second["result"]["answer"]

    # The first approval cannot be used for the second draft.

    with pytest.raises(ConflictError):

        runner.decide(
            people["rita"], first["request_id"],
            second["digest"], "approved"
        )

    assert [
        message["role"] for message in conversation.recent_messages(
            first["thread_id"], people["alice"].user_id, 10
        )
    ] == ["user", "assistant", "assistant", "user", "assistant"]


def test_idempotency_key_creates_one_run(people):

    alice = people["alice"]

    thread_id = conversation.create_thread(alice.user_id)

    first = runner.create_run(alice, thread_id, "Same", "key-1")
    again = runner.create_run(alice, thread_id, "Same", "key-1")

    assert first[0] == again[0]
    assert (first[1], again[1]) == (True, False)

    with pytest.raises(ConflictError):
        runner.create_run(alice, thread_id, "Other", "key-1")


def test_users_cannot_reach_each_other(people, workflow):

    run = ask(people["alice"])

    bob = people["bob"]

    attempts = [
        lambda: runner.get_run(bob, run["run_id"]),
        lambda: runner.recover_run(bob, run["run_id"]),
        lambda: runner.list_runs(bob, run["thread_id"]),
        lambda: runner.create_run(bob, run["thread_id"], "Hello"),
        lambda: conversation.recent_messages(
            run["thread_id"], bob.user_id, 5
        ),
        lambda: conversation.add_message(
            run["thread_id"], bob.user_id, "user", "Hello"
        ),
        lambda: runner.approved_files(bob, run["request_id"])
    ]

    for attempt in attempts:

        with pytest.raises(NotFoundError):
            attempt()

    assert conversation.list_threads(bob.user_id) == []


def test_memories_belong_to_one_user(people):

    alice, bob = people["alice"].user_id, people["bob"].user_id

    saved = persistent_memory.save_memory(
        alice, "I prefer short reports with bullet points"
    )

    again = persistent_memory.save_memory(
        alice, "I prefer short reports with bullet points"
    )

    assert saved["memory_id"] == again["memory_id"]

    question = "Write a short report with bullet points"

    assert len(
        persistent_memory.relevant_memories(alice, question)
    ) == 1

    assert persistent_memory.relevant_memories(bob, question) == []

    assert persistent_memory.relevant_memories(
        alice, "Database server temperature in Iceland"
    ) == []

    with pytest.raises(NotFoundError):
        persistent_memory.delete_memory(bob, saved["memory_id"])

    persistent_memory.delete_memory(alice, saved["memory_id"])

    assert persistent_memory.list_memories(alice) == []


# --------------------------------------------------
# DATABASE ROLE
# --------------------------------------------------

@pytest.mark.parametrize("statement", [
    "UPDATE audit_logs SET outcome = 'x'",
    "DELETE FROM audit_logs",
    "INSERT INTO app_users (user_id, password_hash) "
    "VALUES ('x', 'y')",
    "UPDATE app_users SET is_reviewer = TRUE",
    "CREATE TABLE extra (id int)"
])
def test_memory_role_is_restricted(statement):

    with get_pool().connection() as connection:

        with pytest.raises(
            psycopg.errors.InsufficientPrivilege
        ):
            connection.execute(sql.SQL(statement))


def test_databases_are_separate():

    business = make_url(settings.DATABASE_URL).database
    memory = make_url(settings.MEMORY_DATABASE_URL).database

    for url, database in [
        (settings.MEMORY_DATABASE_URL, business),
        (settings.AGENT_DATABASE_URL, memory),
        (settings.RESEARCH_DATABASE_URL, memory)
    ]:

        engine = create_engine(
            make_url(url).set(database=database)
        )

        with pytest.raises(DBAPIError, match="permission denied"):

            with engine.connect() as connection:
                connection.execute(text("SELECT 1"))

        engine.dispose()


@pytest.mark.parametrize("rewritten, expected", [
    ("Classify 'It is slow'", 'Classify "It is slow"'),
    ('Please classify "It is slow"', 'Please classify "It is slow"')
])
def test_follow_up_keeps_quoted_text(
    monkeypatch, rewritten, expected
):

    model = RunnableLambda(
        lambda _: context_manager.StandaloneQuestion(
            question=rewritten
        )
    )

    monkeypatch.setattr(
        context_manager, "get_llm",
        lambda: SimpleNamespace(
            with_structured_output=lambda _: model
        )
    )

    history = [{"role": "user", "content": "Hello"}]

    assert context_manager.resolve_question(
        'Classify "It is slow"', history
    ) == expected


@pytest.mark.parametrize("question, expected", [
    ("What actions should we take for that segment?", True),
    ("And for two year contracts?", True),
    ("Two year contracts?", True),
    ("Which support category has the most unresolved tickets?",
     False),
    ("What does our refund policy say about manager approval?",
     False)
])
def test_only_follow_ups_are_rewritten(question, expected):

    assert context_manager.needs_context(question) is expected
