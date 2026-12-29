from api.app.services.product_service import resolve_product_name
from api.utils import mock_store


def subscribe(customer_email: str, product_query: str, idempotency_key: str) -> tuple[int, dict]:
    """Email the customer when the product is back in stock. One subscription per customer and product."""
    owner = customer_email.strip().lower()
    product = resolve_product_name(product_query)
    if product is None:
        return 404, {"error": "product_not_found"}
    with mock_store.LOCK:
        existing = mock_store.replayed("restock", owner, idempotency_key) or next(
            (s["subscription_id"] for s in mock_store.SUBSCRIPTIONS.values()
             if s["customer_email"] == owner and s["product_name"] == product), None)
        if existing:
            return 200, {**mock_store.SUBSCRIPTIONS[existing], "replayed": True}
        subscription_id = mock_store.next_id("SUB")
        record = {"subscription_id": subscription_id, "customer_email": owner, "product_name": product,
                  "created_at": mock_store.now()}
        mock_store.SUBSCRIPTIONS[subscription_id] = record
        mock_store.remember("restock", owner, idempotency_key, subscription_id)
        mock_store.send_email(owner, f"We'll tell you when the {product} is back", "restock_subscribed",
                              subscription_id=subscription_id)
        return 201, record
