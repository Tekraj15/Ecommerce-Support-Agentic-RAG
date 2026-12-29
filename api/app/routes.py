import logging
import threading

from flask import Blueprint, current_app, jsonify, request

from api.app.services.order_service import get_order_status
from api.app.services.product_service import get_product_stock
from api.app.services.return_refund_service import (
    get_return_policy,
    get_refund_policy
)
from api.app.services.payment_shipping_service import (
    get_shipping_info,
    get_payment_methods,
    get_payment_policy,
    get_warranty_info
)

logger = logging.getLogger(__name__)
api_blueprint = Blueprint('api', __name__)

# === Core Business Endpoints ===
@api_blueprint.route('/orders/<order_id>', methods=['GET'])
def order_status(order_id):
    """Get order status by order ID. With an X-Customer-Email header, only that customer's
    orders are visible (anonymous calls keep the legacy behaviour until JWT auth in Phase 3)."""
    status = get_order_status(order_id, request.headers.get("X-Customer-Email"))
    return jsonify({"order_id": order_id, "status": status})

@api_blueprint.route('/products/<product_name>/stock', methods=['GET'])
def product_stock(product_name):
    """Get product stock availability"""
    stock = get_product_stock(product_name)
    return jsonify({"product_name": product_name, "stock": stock})


# === Agentic RAG Endpoint ===
# Built on first use rather than at import, so the API starts without RAG credentials.
_default_controller = None
_controller_lock = threading.Lock()


def _get_rag_controller():
    override = current_app.config.get("RAG_CONTROLLER")
    if override is not None:
        return override
    global _default_controller
    with _controller_lock:
        if _default_controller is None:
            from rag.factory import build_rag_controller
            _default_controller = build_rag_controller()  # raises RAGNotConfiguredError; not cached
    return _default_controller


@api_blueprint.route('/rag/query', methods=['POST'])
def rag_query():
    """Full Agentic RAG: retrieval + tools + generation"""
    from rag.factory import RAGNotConfiguredError

    data = request.get_json(silent=True)
    query = data.get("query") if isinstance(data, dict) else None
    if not isinstance(query, str) or not query.strip():
        return jsonify({"error": "Query is required"}), 400

    try:
        controller = _get_rag_controller()
    except RAGNotConfiguredError as e:
        return jsonify({"error": "RAG pipeline is not configured", "detail": str(e)}), 503

    try:
        # Agentic controller: self-correcting retrieval + tool calling
        result = controller.query(query.strip())
    except Exception:
        logger.exception("RAG query failed")
        return jsonify({"error": "Internal error while answering the query"}), 500

    return jsonify({
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "confidence": result.get("confidence", 0.0),
        "tool_calls": result.get("tool_calls", []),
        "hops": result.get("hops", 1),
        "retrieval_retries": result.get("retrieval_retries", 0)
    })


# === RAG Evaluation End-points ===
@api_blueprint.route('/returns/policy', methods=['GET'])
def return_policy():
    product_id = request.args.get('product_id')
    return jsonify(get_return_policy(product_id))

@api_blueprint.route('/refunds/policy', methods=['GET'])
def refund_policy():
    product_id = request.args.get('product_id')
    return jsonify(get_refund_policy(product_id))

@api_blueprint.route('/shipping', methods=['GET'])
def shipping():
    return jsonify(get_shipping_info())

@api_blueprint.route('/payment/methods', methods=['GET'])
def payment_methods():
    return jsonify(get_payment_methods())

@api_blueprint.route('/payment/policy', methods=['GET'])
def payment_policy():
    return jsonify(get_payment_policy())

@api_blueprint.route('/warranty/<product_id>', methods=['GET'])
def warranty(product_id):
    return jsonify(get_warranty_info(product_id))

# === Customer-scoped endpoints (mock platform write side) ===
# The customer comes from X-Customer-Email (development identity; JWT in Phase 3).
from api.app.services.customer_service import list_orders  # noqa: E402
from api.app.services.restock_service import subscribe  # noqa: E402
from api.app.services.return_refund_service import check_return_eligibility, create_return  # noqa: E402
from api.app.services.support_service import create_ticket  # noqa: E402


def _customer():
    email = (request.headers.get("X-Customer-Email") or "").strip().lower()
    return email or None


def _require_customer():
    email = _customer()
    if email is None:
        return None, (jsonify({"error": "X-Customer-Email header required"}), 401)
    return email, None


def _json_body(*required):
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or any(not isinstance(body.get(k), str) or not body[k].strip() for k in required):
        return None, (jsonify({"error": f"JSON body with {', '.join(required)} required"}), 400)
    return body, None


@api_blueprint.route('/customers/me/orders', methods=['GET'])
def my_orders():
    email, error = _require_customer()
    if error:
        return error
    return jsonify({"orders": list_orders(email)})


@api_blueprint.route('/returns/eligibility/<order_id>', methods=['GET'])
def return_eligibility(order_id):
    email, error = _require_customer()
    if error:
        return error
    return jsonify(check_return_eligibility(order_id, email))


@api_blueprint.route('/returns', methods=['POST'])
def returns_create():
    email, error = _require_customer()
    if error:
        return error
    body, error = _json_body("order_id", "idempotency_key")
    if error:
        return error
    status, result = create_return(body["order_id"], email, body["idempotency_key"], body.get("reason"))
    return jsonify(result), status


@api_blueprint.route('/restock-subscriptions', methods=['POST'])
def restock_subscribe():
    email, error = _require_customer()
    if error:
        return error
    body, error = _json_body("product_name", "idempotency_key")
    if error:
        return error
    status, result = subscribe(email, body["product_name"], body["idempotency_key"])
    return jsonify(result), status


@api_blueprint.route('/support-tickets', methods=['POST'])
def support_ticket():
    body, error = _json_body("summary", "reason", "idempotency_key")
    if error:
        return error
    transcript = body.get("transcript") if isinstance(body.get("transcript"), list) else []
    status, result = create_ticket(body["summary"], transcript, body["reason"], body["idempotency_key"], _customer())
    return jsonify(result), status
