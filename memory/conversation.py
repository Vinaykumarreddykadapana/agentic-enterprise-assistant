"""Threads and messages. Every query checks the owner."""

from uuid import uuid4

from memory.connection import execute, fetch_all, fetch_one, get_pool
from memory.security import NotFoundError


def create_thread(user_id, title="New conversation"):

    thread_id = str(uuid4())

    execute(
        """
        INSERT INTO conversation_threads
            (thread_id, user_id, title)
        VALUES (%s, %s, %s)
        """,
        (thread_id, user_id, title[:100])
    )

    return thread_id


def list_threads(user_id, limit=50):

    return fetch_all(
        """
        SELECT thread_id::text, title, created_at, updated_at
        FROM conversation_threads
        WHERE user_id = %s
        ORDER BY updated_at DESC
        LIMIT %s
        """,
        (user_id, limit)
    )


def require_thread(thread_id, user_id):

    """Raise unless the user owns the thread."""

    if not fetch_one(
        """
        SELECT 1 FROM conversation_threads
        WHERE thread_id = %s AND user_id = %s
        """,
        (thread_id, user_id)
    ):
        raise NotFoundError("Conversation not found")


def add_message(thread_id, user_id, role, content):

    with get_pool().connection() as connection:

        with connection.transaction():

            added = connection.execute(
                """
                INSERT INTO conversation_messages
                    (thread_id, role, content)
                SELECT thread_id, %s, %s
                FROM conversation_threads
                WHERE thread_id = %s AND user_id = %s
                """,
                (role, content, thread_id, user_id)
            ).rowcount

            if not added:
                raise NotFoundError("Conversation not found")

            # The first question names the conversation.

            connection.execute(
                """
                UPDATE conversation_threads
                SET updated_at = now(),
                    title = CASE
                        WHEN title = 'New conversation'
                        AND %s = 'user'
                        THEN left(%s, 100)
                        ELSE title
                    END
                WHERE thread_id = %s
                """,
                (role, content, thread_id)
            )


def recent_messages(thread_id, user_id, limit):

    """Return the newest messages, oldest first."""

    require_thread(thread_id, user_id)

    rows = fetch_all(
        """
        SELECT role, content, created_at
        FROM conversation_messages
        WHERE thread_id = %s
        ORDER BY message_id DESC
        LIMIT %s
        """,
        (thread_id, limit)
    )

    return rows[::-1]
