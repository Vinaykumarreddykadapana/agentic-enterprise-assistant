"""
Preferences that a user explicitly asked to keep.

Memories influence presentation only. They are never evidence
and never grant permissions.
"""

from uuid import uuid4

from config.settings import settings

from memory.connection import execute, fetch_all, fetch_one
from memory.security import NotFoundError

from rag.embeddings import generate_embedding


def save_memory(user_id, content):

    content = content.strip()

    if not 1 <= len(content) <= 500:
        raise ValueError("A memory needs 1 to 500 characters")

    # Saving the same text again returns the existing memory.

    return fetch_one(
        """
        INSERT INTO user_memories
            (memory_id, user_id, content, embedding)
        VALUES (%s, %s, %s, %s::vector)
        ON CONFLICT (user_id, content)
        DO UPDATE SET content = EXCLUDED.content
        RETURNING memory_id::text, content, created_at
        """,
        (
            str(uuid4()), user_id, content,
            str(generate_embedding(content))
        )
    )


def list_memories(user_id):

    return fetch_all(
        """
        SELECT memory_id::text, content, created_at
        FROM user_memories
        WHERE user_id = %s
        ORDER BY created_at
        """,
        (user_id,)
    )


def delete_memory(user_id, memory_id):

    if not execute(
        """
        DELETE FROM user_memories
        WHERE memory_id = %s AND user_id = %s
        """,
        (memory_id, user_id)
    ):
        raise NotFoundError("Memory not found")


def relevant_memories(user_id, question):

    """Return the user's own memories closest to the question."""

    embedding = str(generate_embedding(question))

    rows = fetch_all(
        """
        SELECT content
        FROM user_memories
        WHERE user_id = %(user)s
        AND 1 - (embedding <=> %(embedding)s::vector)
            >= %(threshold)s
        ORDER BY embedding <=> %(embedding)s::vector
        LIMIT %(limit)s
        """,
        {
            "user": user_id,
            "embedding": embedding,
            "threshold": settings.MEMORY_MIN_SIMILARITY,
            "limit": settings.MEMORY_TOP_K
        }
    )

    return [row["content"] for row in rows]
