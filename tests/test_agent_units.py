"""Unit tests: entities, product resolution, the business API client, routers and knowledge tool limits."""
import unittest
from unittest import mock

import httpx
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent.business_api import BusinessAPIError
from agent.graph.entities import extract_order_id, normalize_order_id
from agent.graph.routing import KeywordRouter, LLMRouter, router_history
from agent.knowledge import KNOWLEDGE_TOOLS, RAGKnowledge
from agent.templates import TEMPLATES, render
from api.app.services.product_service import resolve_product_name
from tests.agent_helpers import ALICE, BOB, business_api
from tests.fakes import ScriptedChatModel


class TestEntities(unittest.TestCase):
    def test_normalize_order_id(self):
        for raw in ("ORD-1001", "ord1001", "#ORD-1001", "ORD 1001", " ord-1001 "):
            self.assertEqual(normalize_order_id(raw), "ORD-1001", raw)
        self.assertEqual(normalize_order_id("77821"), "77821")

    def test_extract_order_id(self):
        self.assertEqual(extract_order_id("it's #ord1002, thanks"), "ORD-1002")
        self.assertEqual(extract_order_id("order 77821 please"), "77821")
        self.assertIsNone(extract_order_id("no idea, sorry"))


class TestProductResolution(unittest.TestCase):
    def test_lenient_matches(self):
        cases = {"Laptop Pro": "Laptop Pro", "laptop-pro": "Laptop Pro", "the laptop": "Laptop Pro",
                 "galaxy": "Galaxy S21", "Is the Galaxy S21 in stock?": "Galaxy S21",
                 "noise canceling headphones": "Noise-Cancelling Headphones", "headphones": "Noise-Cancelling Headphones"}
        for query, expected in cases.items():
            self.assertEqual(resolve_product_name(query), expected, query)

    def test_no_match(self):
        for query in ("airpods", "", "   ", "a gaming chair"):
            self.assertIsNone(resolve_product_name(query), query)

    def test_phones_are_not_headphones(self):
        for query in ("phones", "phone", "do you have any phones?"):
            self.assertIsNone(resolve_product_name(query), query)
        for query in ("headphone", "headphones", "cancelling headphones"):
            self.assertEqual(resolve_product_name(query), "Noise-Cancelling Headphones", query)


class TestBusinessAPIClient(unittest.TestCase):
    def test_orders_respect_ownership(self):
        api = business_api()
        self.assertTrue(api.get_order("ORD-1001", ALICE).found)
        self.assertFalse(api.get_order("ORD-1001", BOB).found)
        self.assertFalse(api.get_order("ORD-9999", ALICE).found)

    def test_stock_and_policy(self):
        api = business_api()
        info = api.get_stock("the galaxy")
        self.assertEqual((info.found, info.product_name, info.stock, info.restock_date), (True, "Galaxy S21", 0, "2025-11-20"))
        self.assertFalse(api.get_stock("airpods").found)
        self.assertIsNone(api.get_stock("headphones").restock_date)
        self.assertEqual(api.get_return_policy().days, 30)

    def test_http_errors_become_business_api_errors(self):
        api = business_api(httpx.MockTransport(lambda request: httpx.Response(500, text="boom")))
        with self.assertRaises(BusinessAPIError):
            api.get_order("ORD-1001", ALICE)


class TestRouters(unittest.TestCase):
    def test_router_history_starts_with_a_customer_message(self):
        msgs = [AIMessage("a"), HumanMessage("b"), AIMessage("c"), HumanMessage("d")]
        self.assertEqual([m.content for m in router_history(msgs, 2)], ["d"])            # drops the leading "c"
        self.assertEqual([m.content for m in router_history(msgs, 4)], ["b", "c", "d"])  # drops the leading "a"

    def test_llm_router_structured_output(self):
        call = {"name": "RouteDecision", "id": "r1", "type": "tool_call",
                "args": {"routes": ["order_status"], "order_id": "ORD-1001", "product_name": None, "confidence": 0.93}}
        model = ScriptedChatModel(responses=[AIMessage(content="", tool_calls=[call])])
        router = LLMRouter("openai:gpt-5.4-mini", model=model)
        decision, usage = router.route([HumanMessage("ORD-1001")], pending_slot="order_id")
        self.assertEqual(decision.routes, ["order_status"])
        self.assertEqual(decision.order_id, "ORD-1001")
        sent = model.calls[0]
        self.assertIsInstance(sent[0], SystemMessage)
        self.assertIn("asked the customer for their order number", sent[0].content)
        self.assertEqual(sum(isinstance(m, SystemMessage) for m in sent), 1)  # one system message for all providers

    def test_llm_router_rejects_unparseable_output(self):
        model = ScriptedChatModel(responses=[AIMessage(content="order status, I think")])
        with self.assertRaises(ValueError):
            LLMRouter("openai:gpt-5.4-mini", model=model).route([HumanMessage("x")])

    def test_keyword_router(self):
        decision, usage = KeywordRouter().route([AIMessage("hi"), HumanMessage("where is ORD-1001")])
        self.assertEqual(decision.routes, ["order_status"])
        self.assertEqual(usage, {})


class TestKnowledgeTools(unittest.TestCase):
    def test_order_lookup_is_not_available_to_the_knowledge_pipeline(self):
        with mock.patch("rag.factory.build_rag_controller") as build:
            RAGKnowledge()._get_controller()
        tools = build.call_args.kwargs["tools"]
        self.assertEqual(set(tools), set(KNOWLEDGE_TOOLS))
        self.assertNotIn("get_order_status", tools)


class TestTemplates(unittest.TestCase):
    def test_every_template_renders(self):
        values = {"order_id": "ORD-1", "eta": "2025-01-01", "status": "x", "product": "P", "stock": 2, "units": "units",
                  "restock_date": "2025-01-02", "form_url": "https://f", "days": 30, "condition": "", "email": "a@b.c",
                  "return_id": "RET-1", "return_by": "2025-02-01", "refund_time": "5 days", "orders": "- ORD-1",
                  "ticket_id": "TCK-1"}
        for key in TEMPLATES:
            self.assertTrue(render(key, **values), key)


if __name__ == "__main__":
    unittest.main()
