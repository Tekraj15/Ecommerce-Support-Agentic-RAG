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
    "offer_restock": "Would you like me to email you when it's back in stock?",
    "restock_subscribed": "Done! We'll email you at {email} when the {product} is back in stock.",
    "restock_declined": "No problem.",
    # returns
    "sign_in_required_returns": "Please sign in so I can find your orders and set up a return.",
    "no_orders": "I can't find any orders on your account.",
    "ask_return_order": "Which order would you like to return?\n{orders}",
    "ask_return_order_again": "Sorry, which order should I return? Reply with the order number.\n{orders}",
    "return_not_delivered": "Order {order_id} hasn't been delivered yet, so it can't be returned. Once it "
                            "arrives you'll have {days} days to return it.",
    "return_window_expired": "The return window for order {order_id} ({product}) closed on {return_by}, so I "
                             "can't set up a return. If you'd like to discuss it, just ask for a member of our team.",
    "return_already_exists": "There's already a return ({return_id}) for order {order_id}.",
    "return_not_possible": "I couldn't set up a return for order {order_id}. A member of our team can help if "
                           "you ask for one.",
    "confirm_return": "Here's the return I'll set up:\n- Order {order_id} ({product})\n- Send it back {condition}"
                      "by {return_by}\nI'll email you the instructions. Shall I go ahead?",
    "return_created": "Done! Return {return_id} is set up for order {order_id}. We've emailed the instructions "
                      "to {email}. Your refund will be processed within {refund_time} of us receiving the item.",
    "return_cancelled": "OK, I haven't set up the return. Is there anything else I can help with?",
    "return_not_created": "I haven't set up the return.",
    # knowledge gaps and handoff
    "kb_gap": "I don't have that information.",
    "kb_gap_offer_handoff": "I don't have that information. Would you like me to connect you with our support team?",
    "handoff_ticket": "I've passed this conversation to our support team (ticket {ticket_id}). Someone will "
                      "pick it up shortly.",
    "handoff_declined": "No problem. Is there anything else I can help with?",
    # guardrails
    "safe_refusal": "Sorry, I can't help with that. I can help with orders, stock, returns and store policies.",
    "safe_fallback": "Sorry, I can't share that. Is there anything else I can help with?",
    # failures
    "knowledge_unavailable": "I can't look up store policies right now. Please try again shortly, or ask me "
                             "to connect you with our team.",
    "service_unavailable": "I can't reach our order system right now. Please try again in a few minutes.",
}


def render(key: str, **values: object) -> str:
    return TEMPLATES[key].format(**values)
