"""
Run questions with memory, saved progress and human approval.

Every public function takes an Identity from trusted code and
checks it. The command line and the API both use this module.
"""

import contextlib
import logging
import time

from functools import lru_cache
from uuid import uuid4

from langchain_core.callbacks import get_usage_metadata_callback
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command
from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb

from config.settings import settings

from memory import audit
from memory.connection import execute, fetch_all, fetch_one, get_pool
from memory.context_manager import resolve_question
from memory.conversation import (
    add_message,
    recent_messages,
    require_thread
)
from memory.persistent_memory import relevant_memories
from memory.security import (
    ConflictError,
    ForbiddenError,
    NotFoundError
)

from workflows.graph import build_graph


logger = logging.getLogger(__name__)

RECURSION_LIMIT = 60

LOCK_WAIT_SECONDS = 5


@lru_cache(maxsize=1)
def get_graph():

    return build_graph(PostgresSaver(get_pool()))


def graph_config(thread_id):

    return {
        "configurable": {"thread_id": str(thread_id)},
        "recursion_limit": RECURSION_LIMIT
    }


def initial_state(question: str, preferences=(), run_id=""):

    """
    Return a complete state for a new question.

    A thread keeps its checkpoints, so every field must be reset
    here or evidence from the previous question would remain.
    """

    return {

        "run_id": run_id,

        "question": question,

        "preferences": list(preferences),

        "plan": [],

        "current_task": None,

        "evidence": {},

        "report": {},

        "validation": {},

        "validation_feedback": [],

        "errors": [],

        "execution_log": [],

        "tool_calls": [],

        "report_attempts": 0,

        "report_generation_failures": 0,

        "validation_attempts": 0,

        "charts": [],

        "approval": {},

        "files": {},

        "status": "started",

        "final_answer": ""

    }


@contextlib.contextmanager
def thread_lock(thread_id):

    """
    Let one process at a time work on a thread.

    PostgreSQL releases the lock if the process dies.
    """

    with get_pool().connection() as connection:

        # A run's result is visible just before its lock is
        # released, so allow a short wait.

        deadline = time.monotonic() + LOCK_WAIT_SECONDS

        while not connection.execute(
            "SELECT pg_try_advisory_lock("
            "hashtextextended(%s, 0)) AS locked",
            (str(thread_id),)
        ).fetchone()["locked"]:

            if time.monotonic() > deadline:
                raise ConflictError("This conversation is busy")

            time.sleep(0.05)

        try:

            yield

        finally:

            connection.execute(
                "SELECT pg_advisory_unlock("
                "hashtextextended(%s, 0))",
                (str(thread_id),)
            )


# --------------------------------------------------
# RUNS
# --------------------------------------------------

def create_run(identity, thread_id, question, idempotency_key=None):

    """
    Queue a question. Repeating a key returns the first run.
    """

    question = question.strip()

    if not 1 <= len(question) <= 2000:
        raise ValueError("A question needs 1 to 2000 characters")

    require_thread(thread_id, identity.user_id)

    if idempotency_key:

        existing = fetch_one(
            """
            SELECT run_id::text, thread_id::text, question
            FROM workflow_runs
            WHERE user_id = %s AND idempotency_key = %s
            """,
            (identity.user_id, idempotency_key)
        )

        if existing:

            if (
                existing["thread_id"] != str(thread_id)
                or existing["question"] != question
            ):
                raise ConflictError(
                    "This idempotency key was used for "
                    "another question"
                )

            return existing["run_id"], False

    run_id = str(uuid4())

    try:

        execute(
            """
            INSERT INTO workflow_runs (
                run_id, thread_id, user_id,
                question, idempotency_key
            )
            VALUES (%s, %s, %s, %s, %s)
            """,
            (
                run_id, thread_id, identity.user_id,
                question, idempotency_key
            )
        )

    except UniqueViolation as error:

        raise ConflictError(
            "Finish the current question first, including "
            "its approval"
        ) from error

    add_message(thread_id, identity.user_id, "user", question)

    return run_id, True


def get_run(identity, run_id):

    run = fetch_one(
        """
        SELECT
            r.run_id::text, r.thread_id::text,
            r.user_id, r.question,
            r.status, r.result, r.created_at, r.updated_at,
            a.request_id::text, a.digest,
            a.status AS approval_status, a.decided_by, a.reason
        FROM workflow_runs r
        LEFT JOIN approvals a USING (run_id)
        WHERE r.run_id = %s AND r.user_id = %s
        """,
        (run_id, identity.user_id)
    )

    if not run:
        raise NotFoundError("Run not found")

    return run


def list_runs(identity, thread_id):

    require_thread(thread_id, identity.user_id)

    return fetch_all(
        """
        SELECT run_id::text, question, status, created_at
        FROM workflow_runs
        WHERE thread_id = %s
        ORDER BY created_at
        """,
        (thread_id,)
    )


def set_status(run_id, status, result=None):

    execute(
        """
        UPDATE workflow_runs
        SET status = %s,
            result = COALESCE(result, '{}') || %s,
            updated_at = now()
        WHERE run_id = %s
        """,
        (
            status,
            Jsonb(result or {}),
            run_id
        )
    )


def public_result(state):

    """The parts of the graph state that a user may see."""

    return {
        "resolved_question": state["question"],
        "answer": state.get("final_answer") or (
            state.get("report") or {}
        ).get("executive_summary", ""),
        "report": state.get("report") or None,
        "evidence": state.get("evidence", {}),
        "charts": state.get("charts", []),
        "plan": state.get("plan", []),
        "tool_calls": state.get("tool_calls", []),
        "errors": [
            # Only tool errors are written to be shown.
            {"agent": item["agent"], "code": item["code"]}
            for item in state.get("errors", []) if "code" in item
        ],
        "execution_log": state.get("execution_log", [])
    }


def execute_run(identity, run_id):

    """Work on a queued run until it finishes or needs review."""

    run = get_run(identity, run_id)

    with thread_lock(run["thread_id"]):

        if not execute(
            """
            UPDATE workflow_runs
            SET status = 'running', updated_at = now()
            WHERE run_id = %s AND status = 'queued'
            """,
            (run_id,)
        ):
            raise ConflictError("This run has already started")

        try:

            # The last message is the question itself.

            history = recent_messages(
                run["thread_id"],
                identity.user_id,
                settings.MEMORY_HISTORY_MESSAGES + 1
            )[:-1]

            advance(run, initial_state(
                resolve_question(run["question"], history),
                relevant_memories(
                    identity.user_id, run["question"]
                ),
                run_id
            ))

            return save_progress(identity, run)

        except Exception:

            fail_run(identity, run)

            raise


def fail_run(identity, run):

    logger.exception("Run %s failed", run["run_id"])

    set_status(run["run_id"], "failed", {
        "answer": "The run stopped because of an internal error."
    })

    audit.record(
        identity.user_id, "run", "failed",
        run["thread_id"], run["run_id"]
    )


def advance(run, graph_input):

    """Run the graph until it ends or waits for a reviewer."""

    with get_usage_metadata_callback() as usage:

        get_graph().invoke(
            graph_input, config=graph_config(run["thread_id"])
        )

    tokens = sum(
        model["total_tokens"]
        for model in usage.usage_metadata.values()
    )

    if tokens:
        set_status(
            run["run_id"], "running", {"total_tokens": tokens}
        )


def save_progress(identity, run):

    """Copy the graph's outcome to the run. Safe to repeat."""

    state = get_graph().get_state(
        graph_config(run["thread_id"])
    )

    values = state.values

    approval = values["approval"]

    result = public_result(values)

    if state.interrupts:

        status = "awaiting_approval"

        message = result["answer"]

        execute(
            """
            INSERT INTO approvals (request_id, run_id, digest)
            VALUES (%s, %s, %s)
            ON CONFLICT (run_id) DO NOTHING
            """,
            (
                approval["request_id"],
                run["run_id"],
                approval["digest"]
            )
        )

    else:

        status = values["status"]

        message = (
            "The report was approved and exported."
            if status == "completed"
            else result["answer"]
        )

        if values.get("files"):

            execute(
                """
                UPDATE approvals SET files = %s
                WHERE request_id = %s
                """,
                (Jsonb(values["files"]), approval["request_id"])
            )

    set_status(run["run_id"], status, result)

    add_message(
        run["thread_id"], run["user_id"],
        "assistant", message or status
    )

    audit.record(
        identity.user_id, "run", status,
        run["thread_id"], run["run_id"],
        approval.get("request_id")
    )

    return status


def recover_run(identity, run_id):

    """
    Continue a run whose process stopped part-way.

    An approval is only applied if a reviewer already made and
    saved that decision. Otherwise the run keeps waiting.
    """

    run = get_run(identity, run_id)

    with thread_lock(run["thread_id"]):

        # Holding the lock proves that no process is working on
        # it, so a run still marked "running" was interrupted.

        run = get_run(identity, run_id)

        if run["status"] not in {"queued", "running"}:
            raise ConflictError("This run was not interrupted")

        state = get_graph().get_state(
            graph_config(run["thread_id"])
        )

        if state.values.get("run_id") == run_id:

            try:

                if state.interrupts:

                    if run["approval_status"] in {
                        "approved", "rejected"
                    }:

                        advance(run, Command(resume={
                            "request_id": run["request_id"],
                            "digest": run["digest"],
                            "decision": run["approval_status"],
                            "reviewer": run["decided_by"]
                        }))

                elif state.next:

                    advance(run, None)

                return save_progress(identity, run)

            except Exception:

                fail_run(identity, run)

                raise

        # Nothing was saved for this run, so start it again.

        set_status(run_id, "queued")

    return execute_run(identity, run_id)


# --------------------------------------------------
# APPROVALS
# --------------------------------------------------

def require_reviewer(identity):

    if not identity.is_reviewer:
        raise ForbiddenError("Only a reviewer can do this")


def pending_approvals(identity):

    require_reviewer(identity)

    return fetch_all(
        """
        SELECT
            a.request_id::text, a.run_id::text, a.digest,
            a.created_at, r.user_id AS requested_by,
            r.result ->> 'resolved_question' AS question,
            r.result -> 'report' AS report,
            r.result -> 'evidence' AS evidence
        FROM approvals a
        JOIN workflow_runs r USING (run_id)
        WHERE a.status = 'pending'
        ORDER BY a.created_at
        """
    )


def decide(identity, request_id, digest, decision, reason=""):

    """
    Apply a reviewer's decision to the draft they reviewed.

    request_id and digest must come from the reviewer's screen.
    A decision for any other version is refused.
    """

    require_reviewer(identity)

    if decision not in {"approved", "rejected"}:
        raise ValueError("Decide approved or rejected")

    request = fetch_one(
        """
        SELECT
            a.run_id::text, r.thread_id::text, r.user_id
        FROM approvals a
        JOIN workflow_runs r USING (run_id)
        WHERE a.request_id = %s
        """,
        (request_id,)
    )

    if not request:
        raise NotFoundError("Approval request not found")

    def refuse(message, outcome):

        audit.record(
            identity.user_id, "approval", outcome,
            request["thread_id"], request["run_id"], request_id
        )

        raise ConflictError(message)

    with thread_lock(request["thread_id"]):

        state = get_graph().get_state(
            graph_config(request["thread_id"])
        )

        pending = [item.value for item in state.interrupts]

        stored = fetch_one(
            "SELECT status FROM approvals WHERE request_id = %s",
            (request_id,)
        )

        if stored["status"] != "pending":

            refuse(
                "This draft has already been decided", "replayed"
            )

        reviewed = {"request_id": request_id, "digest": digest}

        if pending != [reviewed]:

            refuse(
                "This is not the current draft. Review it again",
                "stale"
            )

        execute(
            """
            UPDATE approvals
            SET status = %s, decided_by = %s,
                reason = %s, decided_at = now()
            WHERE request_id = %s AND status = 'pending'
            """,
            (
                decision, identity.user_id,
                reason[:500] or None, request_id
            )
        )

        audit.record(
            identity.user_id, "approval", decision,
            request["thread_id"], request["run_id"], request_id
        )

        # From here recover_run() can finish the decision.

        set_status(request["run_id"], "running")

        try:

            advance(request, Command(resume={
                **reviewed,
                "decision": decision,
                "reviewer": identity.user_id
            }))

            return save_progress(identity, request)

        except Exception:

            fail_run(identity, request)

            raise


def approved_files(identity, request_id):

    """Paths of an exported report, for its owner or a reviewer."""

    row = fetch_one(
        """
        SELECT a.files, r.user_id
        FROM approvals a
        JOIN workflow_runs r USING (run_id)
        WHERE a.request_id = %s AND a.status = 'approved'
        """,
        (request_id,)
    )

    if (
        not row
        or not row["files"]
        or not (
            row["user_id"] == identity.user_id
            or identity.is_reviewer
        )
    ):
        raise NotFoundError("Report not found")

    return row["files"]
