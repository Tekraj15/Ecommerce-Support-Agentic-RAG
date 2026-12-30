"""
Persistence: the checkpointer (per-conversation state) and the long-term store (per customer).

Postgres when AGENT_DATABASE_URL is set (one connection pool for both), in-memory otherwise.

Long-term store layout (namespace labels may not contain ".", so customers are keyed by a hash
of their email, which also keeps addresses out of the keys):
    ("customers", <customer_key>, "issues")   returns, restock subscriptions, handoffs
    ("analytics", "kb_gaps")                  questions the knowledge base could not answer
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

logger = logging.getLogger(__name__)


@dataclass
class Persistence:
    saver: Any
    store: Any
    kind: str                       # "postgres" | "memory"
    close: Callable[[], None]


def open_persistence(database_url: str | None, pool_size: int = 10) -> Persistence:
    if not database_url:
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.store.memory import InMemoryStore

        logger.warning("AGENT_DATABASE_URL is not set: conversations and customer memory are kept in "
                       "memory and lost on restart")
        return Persistence(InMemorySaver(), InMemoryStore(), "memory", lambda: None)

    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.store.postgres import PostgresStore
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    pool = ConnectionPool(
        conninfo=database_url,
        max_size=pool_size,
        # Hosted Postgres sits behind proxies that drop long-lived connections (Fly.io: after 10 minutes),
        # so recycle them first, and test each one before use instead of failing a customer's turn.
        max_lifetime=540,
        max_idle=300,
        check=ConnectionPool.check_connection,
        # LangGraph's Postgres classes need autocommit, dict rows and no server-side prepared statements.
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=True,
    )
    saver, store = PostgresSaver(pool), PostgresStore(pool)
    saver.setup()  # creates or migrates LangGraph's tables; idempotent
    store.setup()
    return Persistence(saver, store, "postgres", pool.close)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def customer_key(email: str) -> str:
    return hashlib.sha256(email.strip().lower().encode("utf-8")).hexdigest()[:32]


def remember_issue(store, email: str, kind: str, ref: str, **data: Any) -> None:
    """Record a customer issue (return, subscription, handoff). Failures are logged, never raised."""
    try:
        store.put(("customers", customer_key(email), "issues"), f"{kind}:{ref}",
                  {"kind": kind, "ref": ref, "at": now(), **data})
    except Exception:
        logger.exception("Could not record %s %s in customer memory", kind, ref)


def recent_issues(store, email: str, limit: int = 5) -> list[dict[str, Any]]:
    try:
        items = store.search(("customers", customer_key(email), "issues"), limit=50)
    except Exception:
        logger.exception("Could not read customer memory")
        return []
    return sorted((item.value for item in items), key=lambda v: v.get("at", ""), reverse=True)[:limit]


def record_kb_gap(store, question: str) -> None:
    """Log a question the knowledge base could not answer, for KB maintenance.
    Stores the question with personal data masked, truncated."""
    try:
        key = hashlib.sha256(question.strip().lower().encode("utf-8")).hexdigest()[:24]
        from agent.safety import mask_pii

        store.put(("analytics", "kb_gaps"), key, {"question": mask_pii(question.strip())[:300], "at": now()})
    except Exception:
        logger.exception("Could not record a knowledge-base gap")
