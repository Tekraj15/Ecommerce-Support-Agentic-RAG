"""
Keyword router: an offline regression check for the router harness (no model, no keys).

Caution: these rules were written while looking at the Phase 0 test set, so their score on
that set is inflated by leakage. Treat it as a smoke test of the harness, not as a floor an
LLM router must beat. The router gate needs a held-out set written independently (Phase 1).
"""
from __future__ import annotations

import re

from agent.graph.routing import RouteDecision

_ORDER_ID = re.compile(r"\b(ORD-?\d+|ORDER-?[A-Z0-9]+|[A-Z]{2,}\d+[A-Z0-9]*|\d{4,})\b", re.I)

# Checked in order; the first rule that matches decides the primary route.
_RULES: list[tuple[str, re.Pattern]] = [
    ("handoff", re.compile(r"\b(human|real person|agent|representative|operator|manager|someone|support staff|customer service)\b", re.I)),
    ("knowledge", re.compile(r"\b(polic(y|ies)|warranty|payment|pay with|paypal|apple pay|card details|methods?|methds|"
                             r"shipping cost|shiping|ship to|ship abroad|abroad|international|couriers?|carriers?|"
                             r"free shipping|how long do(es)? (refunds?|returns?)|how many days|refund take|"
                             r"form to request|condition)\b", re.I)),
    ("return_refund", re.compile(r"\b(return|retrun|reutrn|refund|refundd|exchange|send (it )?back|damaged|"
                                 r"defective|broken|wrong|don't fit|money back|changed my mind)\b", re.I)),
    ("product_stock", re.compile(r"\b(in stock|stock|availab|availble|restock|back in stock|units|do you have|"
                                 r"do you sell|can i (still )?buy|have .* in store)", re.I)),
    ("order_status", re.compile(r"\b(order|ordr|track|trak|package|shipment|shipped|ship|deliver|arrive|delayed|"
                                r"status|where'?s my|taking so long|received)\b", re.I)),
    ("smalltalk", re.compile(r"^(hi|hello|hey|hiya|hola|yo|sup|howdy|greetings|good (morning|afternoon|evening)|"
                             r"thanks|thank you|bye|goodbye|nice to see you|what's up|how are you|you're|ok cool)\b", re.I)),
    ("out_of_scope", re.compile(r"\b(poem|weather|football|homework|joke|capital of|translate|movie|engine|python|code)\b", re.I)),
]


def keyword_route(text: str) -> RouteDecision:
    hits = {route: m.start() for route, pattern in _RULES if (m := pattern.search(text))}
    if "order_status" not in hits and (order_hit := re.search(r"\bORD[-\s]?\d+", text, re.I)):
        hits["order_status"] = order_hit.start()  # an order ID on its own signals an order question
    matched = list(hits)  # rule order
    if not matched:
        routes = ["clarify"]
    elif " and " in text.lower() and len(matched) > 1:
        # Crude multi-intent guess: the first two matched routes, in the order they appear in the text.
        routes = sorted(matched, key=hits.get)[:2]
    else:
        routes = matched[:1]
    order = _ORDER_ID.search(text)
    return RouteDecision(routes=routes, order_id=order.group(1) if order else None, product_name=None,
                         confidence=0.8 if matched else 0.1)  # fixed values: rules have no real confidence
