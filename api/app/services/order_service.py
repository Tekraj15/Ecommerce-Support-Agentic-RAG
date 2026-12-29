from api.utils.mock_data import ORDERS

def get_order_status(order_id: str, customer_email: str | None = None) -> dict:
    """Order status. With customer_email, another customer's order is reported exactly like a
    missing one, so the response never reveals that the order exists."""
    order = ORDERS.get(order_id, {})
    if customer_email is not None and order.get("user_email", "").lower() != customer_email.strip().lower():
        order = {}
    return {
        "status": order.get("status", "Not found"),
        "eta": order.get("eta"),
        "product_id": order.get("product_id")
    }
