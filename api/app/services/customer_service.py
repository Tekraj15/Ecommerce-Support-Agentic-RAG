from api.utils.mock_data import ORDERS, product_name_for


def list_orders(customer_email: str) -> list[dict]:
    """The customer's orders, newest delivery date first (undelivered orders last)."""
    owner = customer_email.strip().lower()
    orders = [
        {"order_id": order_id, "status": o["status"], "eta": o.get("eta"),
         "product_id": o["product_id"], "product_name": product_name_for(o["product_id"])}
        for order_id, o in ORDERS.items() if o["user_email"].lower() == owner
    ]
    return sorted(orders, key=lambda o: o["eta"] or "", reverse=True)
