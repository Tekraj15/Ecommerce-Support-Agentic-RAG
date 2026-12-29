# api/app/services/return_service.py
from api.utils.mock_data import POLICIES

def get_return_policy(product_id: str = None) -> dict:
    """Return return policy. If product_id given, try product-specific."""
    base = POLICIES["return"]
    if product_id and product_id in POLICIES["products"]:
        specific = POLICIES["products"][product_id].get("return", {})
        return {**base, **specific}
    return base

def get_refund_policy(product_id: str = None) -> dict:
    """Refund policy with dummy form link."""
    base = POLICIES["refund"]
    if product_id and product_id in POLICIES["products"]:
        specific = POLICIES["products"][product_id].get("refund", {})
        return {**base, **specific}
    return base


# === Returns (write side of the mock platform) ===
from datetime import date, timedelta

from api.utils import mock_store
from api.utils.mock_data import ORDERS, product_name_for, today


def _owned_order(order_id: str, customer_email: str) -> dict | None:
    order = ORDERS.get(order_id)
    if order and order["user_email"].lower() == customer_email.strip().lower():
        return order
    return None


def _return_for_order(order_id: str) -> dict | None:
    return next((r for r in mock_store.RETURNS.values() if r["order_id"] == order_id), None)


def check_return_eligibility(order_id: str, customer_email: str) -> dict:
    """Whether the customer can return the order today. Another customer's order is 'not found'."""
    order = _owned_order(order_id, customer_email)
    if order is None:
        return {"order_id": order_id, "found": False, "eligible": False, "reason": "not_found"}
    policy = get_return_policy(order["product_id"])
    result = {"order_id": order_id, "found": True, "status": order["status"],
              "product_name": product_name_for(order["product_id"]), "days": policy["days"],
              "condition": policy.get("condition"), "form_url": policy.get("form_url")}
    existing = _return_for_order(order_id)
    if existing:
        return {**result, "eligible": False, "reason": "already_returned", "return_id": existing["return_id"]}
    if order["status"] != "Delivered" or not order.get("eta"):
        return {**result, "eligible": False, "reason": "not_delivered"}
    delivered = date.fromisoformat(order["eta"])
    return_by = delivered + timedelta(days=policy["days"])
    result |= {"delivered_on": delivered.isoformat(), "return_by": return_by.isoformat()}
    if today() > return_by:
        return {**result, "eligible": False, "reason": "window_expired"}
    return {**result, "eligible": True, "reason": None}


def create_return(order_id: str, customer_email: str, idempotency_key: str, reason: str | None = None) -> tuple[int, dict]:
    """Create a return and email the instructions. Replaying the same idempotency key returns the
    original return instead of creating another. Returns (http_status, body)."""
    owner = customer_email.strip().lower()
    with mock_store.LOCK:
        existing_id = mock_store.replayed("return", owner, idempotency_key)
        if existing_id:
            return 200, {**mock_store.RETURNS[existing_id], "replayed": True}
        eligibility = check_return_eligibility(order_id, owner)
        if not eligibility["found"]:
            return 404, {"error": "order_not_found"}
        if not eligibility["eligible"]:
            return 409, {"error": "not_eligible", "reason": eligibility["reason"],
                         "return_id": eligibility.get("return_id")}
        return_id = mock_store.next_id("RET")
        record = {
            "return_id": return_id, "order_id": order_id, "customer_email": owner,
            "product_name": eligibility["product_name"], "status": "created", "reason": reason,
            "return_by": eligibility["return_by"], "condition": eligibility["condition"],
            "refund_processing_time": get_refund_policy(ORDERS[order_id]["product_id"])["processing_time"],
            "created_at": mock_store.now(),
        }
        mock_store.RETURNS[return_id] = record
        mock_store.remember("return", owner, idempotency_key, return_id)
        mock_store.send_email(owner, f"Your return {return_id}", "return_created", return_id=return_id,
                              order_id=order_id)
        return 201, record
