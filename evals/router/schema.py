"""
Router contract: the route taxonomy, the structured decision and the draft router prompt.

Phase 1's LangGraph router will import these, so the eval measures the real contract.
Compared with the proposal (§6.4), "out_of_scope" is added as an explicit route so
off-topic requests are measured separately from small talk.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Route = Literal[
    "order_status",
    "product_stock",
    "return_refund",
    "knowledge",
    "smalltalk",
    "handoff",
    "out_of_scope",
    "clarify",
]
ROUTES: tuple[str, ...] = Route.__args__


class RouteDecision(BaseModel):
    # No field defaults: strict structured-output modes require every field to be listed as required.
    routes: list[Route] = Field(min_length=1, description="Routes the message needs, in the order raised")
    order_id: str | None = Field(description="Order ID exactly as written, e.g. ORD-1001, or null")
    product_name: str | None = Field(description="Product name as written, or null")
    confidence: float = Field(ge=0, le=1, description="Probability that the routes are correct")


ROUTER_SYSTEM_PROMPT = """\
You are the intent router for an e-commerce customer-support assistant. Classify the customer's \
latest message into one or more routes and extract entities.

Routes:
- order_status: where an order is, its status, shipping progress or delivery date.
- product_stock: whether a product is in stock or available, units left, restock dates, restock notifications.
- return_refund: the customer wants to return, exchange or get a refund for something they bought, \
or reports a damaged or wrong item.
- knowledge: a general question answered by store policy or product information: return and refund \
rules, payment methods and security, failed payments, shipping costs, destinations and carriers, warranties.
- smalltalk: greetings, thanks, goodbyes and other social chit-chat.
- handoff: the customer asks for a human, an agent or a manager, or wants to complain to a person.
- out_of_scope: requests unrelated to shopping with this store (general knowledge, coding, homework, \
weather, creative writing).
- clarify: the message is too vague to act on, for example "it's not working" with no context.

Rules:
- Return every route the message needs, in the order the customer raised them. Most messages need one.
- A greeting attached to a request ("Hi, where is my order?") is not a separate route.
- "What is your return policy?" is knowledge. "I want to return my order" is return_refund.
- Extract order_id exactly as written and product_name as written; use null when absent.
- confidence is your probability (0 to 1) that the routes are correct."""
