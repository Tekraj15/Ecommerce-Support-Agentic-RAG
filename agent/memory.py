"""Checkpointer factory: Postgres when AGENT_DATABASE_URL is set, in-memory otherwise."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)


@dataclass
class Checkpointer:
    saver: Any
    kind: str                       # "postgres" | "memory"
    close: Callable[[], None]


def open_checkpointer(database_url: str | None, pool_size: int = 10) -> Checkpointer:
    if not database_url:
        from langgraph.checkpoint.memory import InMemorySaver

        logger.warning("AGENT_DATABASE_URL is not set: conversations are kept in memory and lost on restart")
        return Checkpointer(InMemorySaver(), "memory", lambda: None)

    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    pool = ConnectionPool(
        conninfo=database_url,
        max_size=pool_size,
        # PostgresSaver needs autocommit, dict rows, and no server-side prepared statements.
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=True,
    )
    saver = PostgresSaver(pool)
    saver.setup()  # creates or migrates LangGraph's checkpoint tables; idempotent
    return Checkpointer(saver, "postgres", pool.close)
