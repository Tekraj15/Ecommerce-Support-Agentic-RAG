"""Tests for the model factory (decision D2: models are configuration)."""
import os
import unittest
from unittest import mock

from rag.factory import missing_rag_config
from rag.models import (ModelConfigError, build_chat_model, get_settings, missing_env_for,
                        missing_package_for, parse_spec, structured_output_method)


class TestModelFactory(unittest.TestCase):
    def test_parse_spec(self):
        self.assertEqual(parse_spec("openai:gpt-5.4-mini"), ("openai", "gpt-5.4-mini"))
        self.assertEqual(parse_spec("deepseek-compat:deepseek-flash"), ("deepseek-compat", "deepseek-flash"))
        for bad in ("gpt-5", ":model", "openai:", ""):
            with self.assertRaises(ModelConfigError):
                parse_spec(bad)

    def test_missing_key_is_a_config_error(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(missing_env_for("openai:gpt-5.4-mini"), "OPENAI_API_KEY")
            with self.assertRaisesRegex(ModelConfigError, "OPENAI_API_KEY"):
                build_chat_model("openai:gpt-5.4-mini")

    def test_deepseek_compat_uses_openai_client_with_thinking_disabled(self):
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}, clear=True):
            model = build_chat_model("deepseek-compat:deepseek-flash")
        self.assertEqual(type(model).__name__, "ChatOpenAI")
        self.assertEqual(model.model_name, "deepseek-flash")
        self.assertEqual(model.openai_api_base, "https://api.deepseek.com")
        self.assertEqual(model.extra_body, {"thinking": {"type": "disabled"}})
        self.assertEqual(structured_output_method("deepseek-compat:deepseek-flash"), "function_calling")
        self.assertIsNone(structured_output_method("openai:gpt-5.4-mini"))

    def test_package_check(self):
        for spec in ("openai:gpt-5.4-mini", "anthropic:claude-haiku-5-5", "deepseek:deepseek-v4-pro"):
            self.assertIsNone(missing_package_for(spec), spec)

    def test_anthropic_spec(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}, clear=True):
            model = build_chat_model("anthropic:claude-haiku-5-5")
        self.assertEqual(type(model).__name__, "ChatAnthropic")
        self.assertEqual(model.model, "claude-haiku-5-5")

    def test_deepseek_thinking_mode_sends_reasoning_back(self):
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}, clear=True):
            model = build_chat_model("deepseek:deepseek-v4-pro")
        self.assertEqual(model.api_base, "https://api.deepseek.com")
        history = [
            HumanMessage("where is ORD-1001?"),
            AIMessage(content="", additional_kwargs={"reasoning_content": "Call the order tool."},
                      tool_calls=[{"name": "get_order_status", "args": {"order_id": "ORD-1001"},
                                   "id": "c1", "type": "tool_call"}]),
            ToolMessage(content='{"status": "Shipped"}', tool_call_id="c1"),
            AIMessage(content="It shipped."),  # an assistant turn without reasoning stays untouched
            HumanMessage("thanks"),
        ]
        assistant = [m for m in model._get_request_payload(history)["messages"] if m["role"] == "assistant"]
        self.assertEqual(assistant[0]["reasoning_content"], "Call the order tool.")
        self.assertNotIn("reasoning_content", assistant[1])

    def test_generator_loop_keeps_reasoning_for_the_next_request(self):
        # The generator appends the model's AIMessage as-is, so its reasoning reaches the payload.
        from langchain_core.messages import AIMessage

        from rag.generation.generator import RAGGenerator
        from tests.fakes import ScriptedChatModel

        first = AIMessage(content="", additional_kwargs={"reasoning_content": "think"},
                          tool_calls=[{"name": "get_order_status", "args": {"order_id": "ORD-1001"},
                                       "id": "c1", "type": "tool_call"}])
        llm = ScriptedChatModel(responses=[first, AIMessage(content="Shipped.")])
        RAGGenerator(llm=llm).generate([{"role": "user", "content": "where is ORD-1001?"}])
        replayed = [m for m in llm.calls[1] if isinstance(m, AIMessage)][0]
        self.assertEqual(replayed.additional_kwargs["reasoning_content"], "think")

    def test_settings_defaults_and_overrides(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            s = get_settings()
            self.assertEqual(s.generator, "deepseek-compat:deepseek-flash")
            self.assertIsNone(s.temperature)
        with mock.patch.dict(os.environ, {"GENERATOR_MODEL": "openai:gpt-5.4", "LLM_TEMPERATURE": "0.2"}, clear=True):
            s = get_settings()
            self.assertEqual(s.generator, "openai:gpt-5.4")
            self.assertEqual(s.temperature, 0.2)

    def test_default_generator_wiring(self):
        from rag.agents.tools.tool_registry import TOOL_REGISTRY
        from rag.generation.generator import RAGGenerator

        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}, clear=True):
            gen = RAGGenerator()  # no network at construction
        self.assertEqual(type(gen.llm).__name__, "ChatOpenAI")
        self.assertEqual(len(gen._llm_with_tools.kwargs["tools"]), len(TOOL_REGISTRY))

    def test_build_rag_controller_wiring(self):
        from rag.factory import build_rag_controller

        env = {"PINECONE_API_KEY": "p", "OPENAI_API_KEY": "o", "DEEPSEEK_API_KEY": "d"}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("rag.retrieval.vector_store.PineconeVectorStore") as store_cls:
            controller = build_rag_controller()
        store_cls.assert_called_once()
        self.assertTrue(controller.use_hyde)
        self.assertEqual(type(controller.generator.llm).__name__, "ChatOpenAI")

    def test_missing_rag_config_lists_everything(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(missing_rag_config(), ["DEEPSEEK_API_KEY", "OPENAI_API_KEY", "PINECONE_API_KEY"])
        with mock.patch.dict(os.environ, {"PINECONE_API_KEY": "x", "OPENAI_API_KEY": "y", "DEEPSEEK_API_KEY": "z"},
                             clear=True):
            self.assertEqual(missing_rag_config(), [])


if __name__ == "__main__":
    unittest.main()
