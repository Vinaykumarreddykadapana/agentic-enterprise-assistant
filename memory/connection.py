"""Connection pool for the memory database."""

import atexit

from functools import lru_cache

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from config.settings import settings


@lru_cache(maxsize=1)
def get_pool():

    if not settings.MEMORY_DATABASE_URL:

        raise RuntimeError(
            "MEMORY_DATABASE_URL is missing. "
            "Run: python -m memory.setup"
        )

    # LangGraph's PostgresSaver requires autocommit and
    # dictionary rows.

    pool = ConnectionPool(
        settings.MEMORY_DATABASE_URL.replace("+psycopg", "", 1),
        min_size=1,
        max_size=10,
        timeout=10,
        open=True,
        kwargs={
            "autocommit": True,
            "row_factory": dict_row,
            "prepare_threshold": 0,
            "connect_timeout": 5
        }
    )

    atexit.register(pool.close)

    return pool


def fetch_all(query, parameters=()):

    with get_pool().connection() as connection:
        return connection.execute(query, parameters).fetchall()


def fetch_one(query, parameters=()):

    with get_pool().connection() as connection:
        return connection.execute(query, parameters).fetchone()


def execute(query, parameters=()):

    """Run a statement and return the number of changed rows."""

    with get_pool().connection() as connection:
        return connection.execute(query, parameters).rowcount
