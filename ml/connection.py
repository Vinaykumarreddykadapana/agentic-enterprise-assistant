"""
Connection for batch predictions.

The ingestion role reads customers and writes predictions. The
agents cannot use it: they read predictions through MCP.
"""

from functools import lru_cache

from sqlalchemy import create_engine

from config.settings import settings


@lru_cache(maxsize=1)
def get_ingest_engine():

    if not settings.INGEST_DATABASE_URL:

        raise RuntimeError(
            "INGEST_DATABASE_URL is missing. See .env.example."
        )

    return create_engine(
        settings.INGEST_DATABASE_URL,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 5}
    )
