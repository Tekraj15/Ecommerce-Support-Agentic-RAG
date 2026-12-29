from api.utils import mock_store


def create_ticket(summary: str, transcript: list[dict], reason: str, idempotency_key: str,
                  customer_email: str | None = None) -> tuple[int, dict]:
    """Queue a conversation for a human agent. Replaying the idempotency key returns the same ticket."""
    owner = (customer_email or "anonymous").strip().lower()
    with mock_store.LOCK:
        existing = mock_store.replayed("ticket", owner, idempotency_key)
        if existing:
            return 200, {**mock_store.TICKETS[existing], "replayed": True}
        ticket_id = mock_store.next_id("TCK")
        record = {"ticket_id": ticket_id, "customer_email": customer_email, "reason": reason, "summary": summary,
                  "transcript": transcript[-20:], "status": "open", "created_at": mock_store.now()}
        mock_store.TICKETS[ticket_id] = record
        mock_store.remember("ticket", owner, idempotency_key, ticket_id)
        return 201, record
