"""Append-only audit trail."""

from memory.connection import execute


def record(
    actor,
    action,
    outcome,
    thread_id=None,
    run_id=None,
    request_id=None,
    detail=None
):

    """Store identifiers and outcomes, never user content."""

    execute(
        """
        INSERT INTO audit_logs (
            actor, action, outcome,
            thread_id, run_id, request_id, detail
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        (
            actor, action, outcome,
            thread_id, run_id, request_id, detail
        )
    )
