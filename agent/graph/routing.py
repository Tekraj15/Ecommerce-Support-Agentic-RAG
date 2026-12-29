"""
Router contract and implementations.

The router turns the latest customer message (with a little history) into a structured
RouteDecision. The graph's Python edges then decide what runs: the LLM proposes, code disposes.

    LLMRouter      production: a chat model with structured output (model chosen by ROUTER_MODEL)
    KeywordRouter  offline development only (ROUTER_MODEL=keyword); see keyword_rules.py

Compared with the proposal (§6.4), "out_of_scope" is an explicit route, so off-topic requests
are measured separately from small talk.
"""
from __future__ import annotations

import logging
from typing import Literal, Protocol, Sequence

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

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
TRANSACTIONAL_ROUTES = frozenset({"order_status", "product_stock", "return_refund"})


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

SLOT_LABELS = {"order_id": "order number", "product_name": "product name"}

Usage = dict[str, int]


class Router(Protocol):
    def route(self, messages: Sequence[BaseMessage], pending_slot: str | None = None) -> tuple[RouteDecision, Usage]:
        ...


def router_history(messages: Sequence[BaseMessage], limit: int) -> list[BaseMessage]:
    """The last `limit` messages, starting at a customer message (some providers require that)."""
    recent = list(messages)[-limit:]
    while recent and not isinstance(recent[0], HumanMessage):
        recent.pop(0)
    return recent


def latest_customer_text(messages: Sequence[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message.text
    return ""


class LLMRouter:
    def __init__(self, spec: str, model=None):
        from rag.models import build_chat_model, structured_output_method

        self.spec = spec
        model = model if model is not None else build_chat_model(spec)
        method = structured_output_method(spec)
        kwargs = {"include_raw": True} | ({"method": method} if method else {})
        self._structured = model.with_structured_output(RouteDecision, **kwargs)

    def route(self, messages: Sequence[BaseMessage], pending_slot: str | None = None) -> tuple[RouteDecision, Usage]:
        system = ROUTER_SYSTEM_PROMPT
        if pending_slot:
            system += (f"\n\nContext: the assistant has just asked the customer for their "
                       f"{SLOT_LABELS.get(pending_slot, pending_slot)}. If the latest message supplies it, "
                       f"extract it and use the route the question belongs to.")
        out = self._structured.invoke([SystemMessage(system), *messages])
        if out.get("parsing_error") or out.get("parsed") is None:
            raise ValueError(f"unparseable router output: {out.get('parsing_error')}")
        usage = getattr(out["raw"], "usage_metadata", None) or {}
        return out["parsed"], {"input_tokens": usage.get("input_tokens", 0),
                               "output_tokens": usage.get("output_tokens", 0)}


class KeywordRouter:
    """Offline development fallback. Not for production: see keyword_rules.py."""

    spec = "keyword"

    def route(self, messages: Sequence[BaseMessage], pending_slot: str | None = None) -> tuple[RouteDecision, Usage]:
        from agent.graph.keyword_rules import keyword_route

        return keyword_route(latest_customer_text(messages)), {}


def build_router(spec: str) -> Router:
    if spec == "keyword":
        logger.warning("ROUTER_MODEL=keyword: using the offline keyword router (development only)")
        return KeywordRouter()
    return LLMRouter(spec)
