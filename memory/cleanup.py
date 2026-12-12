"""
Delete old conversations, their checkpoints and audit entries.

Run with: python -m memory.cleanup --days 90

Exported report files are not deleted. Deleting a saved memory
does not remove it from older checkpoints; this command does,
once the conversation is old enough.
"""

import argparse

from sqlalchemy.engine import make_url

from config.settings import settings

from memory.setup import admin_connection


def cleanup(days, audit_days):

    # The application role cannot delete audit entries, so this
    # maintenance command uses the administrator connection.

    database = make_url(settings.MEMORY_DATABASE_URL).database

    with admin_connection(database) as connection:

        with connection.transaction():

            threads = [
                row[0] for row in connection.execute(
                    """
                    DELETE FROM conversation_threads
                    WHERE updated_at
                        < now() - make_interval(days => %s)
                    RETURNING thread_id::text
                    """,
                    (days,)
                ).fetchall()
            ]

            for table in (
                "checkpoint_writes",
                "checkpoint_blobs",
                "checkpoints"
            ):

                connection.execute(
                    f"DELETE FROM {table} "
                    "WHERE thread_id = ANY(%s)",
                    (threads,)
                )

            audits = connection.execute(
                """
                DELETE FROM audit_logs
                WHERE occurred_at
                    < now() - make_interval(days => %s)
                """,
                (audit_days,)
            ).rowcount

    print(
        f"Deleted {len(threads)} conversations "
        f"and {audits} audit entries"
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--days", type=int, required=True)
    parser.add_argument("--audit-days", type=int, default=365)

    arguments = parser.parse_args()

    if arguments.days < 1 or arguments.audit_days < 1:
        parser.error("Use at least 1 day")

    cleanup(arguments.days, arguments.audit_days)
