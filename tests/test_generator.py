"""Tests for the generator's tool loop and the tool registry."""
import json
import unittest

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from rag.agents.tools.tool_registry import TOOL_REGISTRY
from rag.generation.generator import FALLBACK_RESPONSE, RAGGenerator
from tests.fakes import ScriptedChatModel, tool_call


class TestToolRegistry(unittest.TestCase):
    def test_order_status_tool(self):
        out = TOOL_REGISTRY["get_order_status"].execute({"order_id": "ORD-1001"})
        self.assertEqual(out["status"], "Shipped")

    def test_stock_tool_accepts_the_schema_argument_name(self):
        # The schema advertises product_name; the service used to require product_id (TypeError).
        out = TOOL_REGISTRY["check_product_stock"].execute({"product_name": "Laptop Pro"})
        self.assertEqual(out["stock"], 8)

    def test_schemas_are_openai_function_format(self):
        for tool in TOOL_REGISTRY.values():
            schema = tool.to_schema()
            self.assertEqual(schema["type"], "function")
            self.assertIn("parameters", schema["function"])


class TestRAGGenerator(unittest.TestCase):
    def test_plain_answer(self):
        llm = ScriptedChatModel(responses=[AIMessage(content="Returns are accepted within 30 days.")])
        out = RAGGenerator(llm=llm).generate([{"role": "user", "content": "return policy?"}])
        self.assertEqual(out, {"response": "Returns are accepted within 30 days.", "tool_calls": [], "tool_rounds": 0})
        self.assertIsInstance(llm.calls[0][0], HumanMessage)
        self.assertEqual(len(llm.bound_tools), len(TOOL_REGISTRY))

    def test_tool_round_trip(self):
        llm = ScriptedChatModel(responses=[
            tool_call("get_order_status", {"order_id": "ORD-1001"}),
            AIMessage(content="Your order has shipped."),
        ])
        out = RAGGenerator(llm=llm).generate([{"role": "user", "content": "where is ORD-1001?"}])
        self.assertEqual(out["response"], "Your order has shipped.")
        self.assertEqual(out["tool_rounds"], 1)
        self.assertEqual(out["tool_calls"][0]["tool"], "get_order_status")
        self.assertEqual(out["tool_calls"][0]["output"]["status"], "Shipped")

        second_call = llm.calls[1]
        # The assistant turn appears exactly once, followed by its tool result.
        self.assertEqual(sum(isinstance(m, AIMessage) for m in second_call), 1)
        tool_msg = second_call[-1]
        self.assertIsInstance(tool_msg, ToolMessage)
        self.assertEqual(tool_msg.tool_call_id, "call_1")
        self.assertEqual(json.loads(tool_msg.content)["status"], "Shipped")

    def test_parallel_tool_calls_append_one_assistant_message(self):
        two_calls = AIMessage(content="", tool_calls=[
            {"name": "get_order_status", "args": {"order_id": "ORD-1001"}, "id": "c1", "type": "tool_call"},
            {"name": "check_product_stock", "args": {"product_name": "Galaxy S21"}, "id": "c2", "type": "tool_call"},
        ])
        llm = ScriptedChatModel(responses=[two_calls, AIMessage(content="done")])
        out = RAGGenerator(llm=llm).generate([{"role": "user", "content": "both please"}])
        self.assertEqual([t["tool"] for t in out["tool_calls"]], ["get_order_status", "check_product_stock"])
        second_call = llm.calls[1]
        self.assertEqual(sum(isinstance(m, AIMessage) for m in second_call), 1)
        self.assertEqual([m.tool_call_id for m in second_call if isinstance(m, ToolMessage)], ["c1", "c2"])

    def test_unknown_tool_is_reported_to_the_model(self):
        llm = ScriptedChatModel(responses=[tool_call("delete_everything", {}), AIMessage(content="Sorry.")])
        out = RAGGenerator(llm=llm).generate([{"role": "user", "content": "x"}])
        self.assertIn("Unknown tool", out["tool_calls"][0]["output"]["error"])
        self.assertEqual(out["response"], "Sorry.")

    def test_tool_budget_exhausted(self):
        llm = ScriptedChatModel(responses=[tool_call("get_order_status", {"order_id": "ORD-1001"}, f"c{i}")
                                           for i in range(3)])
        with self.assertLogs("rag.generation.generator", level="WARNING"):
            out = RAGGenerator(llm=llm, max_tool_rounds=2).generate([{"role": "user", "content": "x"}])
        self.assertEqual(out["response"], FALLBACK_RESPONSE)
        self.assertEqual(out["error"], "tool budget exhausted")
        self.assertEqual(len(out["tool_calls"]), 2)

    def test_model_error_returns_fallback_with_error(self):
        llm = ScriptedChatModel(responses=[RuntimeError("provider down")])
        with self.assertLogs("rag.generation.generator", level="ERROR"):
            out = RAGGenerator(llm=llm).generate([{"role": "user", "content": "x"}])
        self.assertEqual(out["response"], FALLBACK_RESPONSE)
        self.assertIn("provider down", out["error"])

    def test_without_tools_uses_the_unbound_model(self):
        llm = ScriptedChatModel(responses=[AIMessage(content="ok")])
        out = RAGGenerator(llm=llm, tools={}).generate([{"role": "system", "content": "s"},
                                                        {"role": "user", "content": "u"}], use_tools=False)
        self.assertEqual(out["response"], "ok")


if __name__ == "__main__":
    unittest.main()
