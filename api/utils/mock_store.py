"""
Write side of the mock e-commerce platform: returns, restock subscriptions, support tickets
and an outbox of emails the platform "sent". In memory, so it resets on restart; reset() for
tests and simulations. A real deployment would call the e-commerce platform instead.
"""
import threading
from datetime import datetime, timezone

LOCK = threading.RLock()
RETURNS: dict[str, dict] = {}
SUBSCRIPTIONS: dict[str, dict] = {}
TICKETS: dict[str, dict] = {}
OUTBOX: list[dict] = []
_IDEMPOTENCY: dict[tuple[str, str, str], str] = {}   # (kind, owner, key) -> resource id
_COUNTERS: dict[str, int] = {}


def reset() -> None:
    with LOCK:
        for table in (RETURNS, SUBSCRIPTIONS, TICKETS, _IDEMPOTENCY, _COUNTERS):
            table.clear()
        OUTBOX.clear()


def next_id(prefix: str) -> str:
    with LOCK:
        _COUNTERS[prefix] = _COUNTERS.get(prefix, 0) + 1
        return f"{prefix}-{1000 + _COUNTERS[prefix]}"


def replayed(kind: str, owner: str, key: str) -> str | None:
    return _IDEMPOTENCY.get((kind, owner, key))


def remember(kind: str, owner: str, key: str, resource_id: str) -> None:
    _IDEMPOTENCY[(kind, owner, key)] = resource_id


def send_email(to: str, subject: str, kind: str, **data) -> None:
    OUTBOX.append({"to": to, "subject": subject, "kind": kind, "sent_at": now(), **data})


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
