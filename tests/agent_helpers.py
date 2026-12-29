"""Builders for agent tests: a scripted router and a service wired to the real Flask business API."""
from __future__ import annotations

import httpx
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from agent.business_api import BusinessAPI
from agent.graph.builder import build_graph
from agent.graph.nodes import AgentDeps
from agent.graph.routing import RouteDecision, latest_customer_text
from agent.knowledge import KnowledgeUnavailable
from agent.service import ChatService
from agent.settings import AgentSettings
from api.app import create_app as create_flask_app

ALICE = "alice@example.com"   # owns ORD-1001 (Shipped, eta 2025-11-08)
BOB = "bob@example.com"       # owns ORD-1002 (Processing)
CARL = "carl@example.com"     # owns ORD-1003 (Delivered)


def decision(*routes: str, order_id: str | None = None, product_name: str | None = None,
             confidence: float = 0.9) -> RouteDecision:
    return RouteDecision(routes=list(routes), order_id=order_id, product_name=product_name, confidence=confidence)


class ScriptedRouter:
    """Returns the decision scripted for the latest customer message (clarify if none)."""

    def __init__(self, table: dict[str, RouteDecision | Exception] | None = None):
        self.table = dict(table or {})
        self.calls: list[tuple[str, str | None]] = []

    def route(self, messages, pending_slot=None):
        text = latest_customer_text(messages)
        self.calls.append((text, pending_slot))
        scripted = self.table.get(text, decision("clarify", confidence=0.2))
        if isinstance(scripted, Exception):
            raise scripted
        return scripted, {}


class FakeKnowledge:
    def __init__(self, answer: str = "Shipping is free on orders over $50.", unavailable: bool = False):
        self.answer_text, self.unavailable, self.questions = answer, unavailable, []

    def answer(self, question: str, history=None):
        self.questions.append(question)
        if self.unavailable:
            raise KnowledgeUnavailable("missing environment variables: PINECONE_API_KEY")
        return {"answer": self.answer_text, "sources": [{"source": "payment_and_shipping_options.md", "score": 0.71}]}


def business_api(transport: httpx.BaseTransport | None = None) -> BusinessAPI:
    return BusinessAPI("http://business/api", transport=transport or httpx.WSGITransport(app=create_flask_app()))


def make_service(router, knowledge=None, business=None, saver=None, store=None, **settings) -> ChatService:
    deps = AgentDeps(router=router, business=business or business_api(), knowledge=knowledge or FakeKnowledge(),
                     settings=AgentSettings(auth_mode="dev", _env_file=None, **settings))
    return ChatService(build_graph(deps, saver if saver is not None else InMemorySaver(),
                                   store if store is not None else InMemoryStore()))


def turn(service: ChatService, thread_id: str, text: str, customer: str | None = ALICE) -> dict:
    """Run one turn; return {"reply", "routes", "interrupt", "done", "events"}."""
    events = list(service.send(thread_id, text, customer))
    done = next(e["data"] for e in events if e["event"] == "done")
    return {
        "reply": "\n\n".join(e["data"]["content"] for e in events if e["event"] == "message"),
        "routes": done["routes"],
        "interrupt": next((e["data"] for e in events if e["event"] == "interrupt"), None),
        "done": done,
        "events": events,
    }
