"""
Response templates: canned text for every message whose wording matters (policy-binding facts,
slot questions, refusals). The LLM writes only knowledge answers. Equivalent to Rasa's utter_* responses.
"""
from __future__ import annotations

TEMPLATES: dict[str, str] = {
    # small talk and conversation control
    "greet": "Hello! I can track orders, check stock, and answer questions about returns, refunds, "
             "shipping, payments and warranties. How can I help?",
    "thanks": "You're welcome! Is there anything else I can help with?",
    "bye": "Thanks for chatting with us. Have a great day!",
    "smalltalk": "Happy to chat! I can help with orders, stock, returns and store policies. What do you need?",
    "out_of_scope": "Sorry, I can only help with shopping here: orders, stock, returns, shipping, payments "
                    "and warranties.",
    "clarify": "Sorry, I didn't quite get that. Is this about an order, a product's stock, a return, or one "
               "of our policies?",
    "handoff": "I'll connect you with a member of our support team. They'll pick up this conversation shortly.",
    "handoff_after_failures": "I'm having trouble understanding, so I'll connect you with a member of our "
                              "support team. They'll pick up this conversation shortly.",
    # slot filling
    "ask_order_id": "Could you share your order number? It looks like ORD-1001.",
    "ask_order_id_again": "I couldn't find an order number in that. Could you send it again? It looks like ORD-1001.",
    "give_up_order_id": "I still don't have an order number, so I'll leave it there. Send it whenever you're ready.",
    "ask_product_name": "Which product would you like me to check?",
    "ask_product_name_again": "Sorry, I didn't catch the product. Which one should I check?",
    "give_up_product_name": "I still don't know which product you mean, so I'll leave it there. Ask again any time.",
    # orders
    "sign_in_required": "Please sign in so I can look up your orders.",
    "order_shipped": "Order {order_id} has shipped and should arrive by {eta}.",
    "order_shipped_no_eta": "Order {order_id} has shipped.",
    "order_processing": "Order {order_id} is still being processed, so there's no delivery date yet.",
    "order_delivered": "Order {order_id} was delivered on {eta}.",
    "order_delivered_no_date": "Order {order_id} has been delivered.",
    "order_other": "The status of order {order_id} is: {status}.",
    # Also used for other customers' orders, so the reply never reveals that such an order exists.
    "order_not_found": "I couldn't find an order with the number {order_id} on your account. Could you check it?",
    # stock
    "stock_available": "Yes, we have {stock} {units} of the {product} in stock.",
    "stock_out": "We're out of stock on the {product} right now. We expect more on {restock_date}.",
    "stock_out_no_date": "We're out of stock on the {product} right now, and there's no restock date yet.",
    "stock_unknown_product": "I couldn't find \"{product}\" in our catalogue. Could you check the product name?",
    # returns (interim until the Phase 2 returns flow)
    "return_instructions": "To start a return, fill in the return form at {form_url} with your order number. "
                           "Most items can be returned within {days} days{condition}.",
    # failures
    "knowledge_unavailable": "I can't look up store policies right now. Please try again shortly, or ask me "
                             "to connect you with our team.",
    "service_unavailable": "I can't reach our order system right now. Please try again in a few minutes.",
}


def render(key: str, **values: object) -> str:
    return TEMPLATES[key].format(**values)
