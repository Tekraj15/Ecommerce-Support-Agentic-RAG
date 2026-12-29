"""Tests for the agentic RAG controller's control flow."""
import unittest

from rag.agents.agentic_controller import AgenticRAGController


class FakeRetriever:
    def __init__(self, score):
        self.score = score
        self.queries = []

    def retrieve(self, query, **kwargs):
        self.queries.append(query)
        return [{"id": "1", "text": "Return within 30 days.", "score": self.score, "metadata": {"source": "r.md"}}]


class FakeGenerator:
    def __init__(self, results):
        self.results = list(results)
        self.prompts = []

    def generate(self, messages, use_tools=True):
        self.prompts.append(messages[0]["content"])
        return self.results.pop(0)


def controller(score, results, **kwargs):
    return AgenticRAGController(FakeRetriever(score), generator=FakeGenerator(results),
                                confidence_threshold=0.6, **kwargs)


class TestAgenticRAGController(unittest.TestCase):
    def test_confident_answer_returns_immediately(self):
        c = controller(0.9, [{"response": "30 days.", "tool_calls": [], "tool_rounds": 0}])
        out = c.query("return policy?")
        self.assertEqual(out["answer"], "30 days.")
        self.assertEqual(out["retrieval_retries"], 0)
        self.assertEqual(out["sources"], [{"source": "r.md", "score": 0.9}])
        self.assertEqual(out["hops"], 1)
        self.assertEqual(len(out["retrieved_docs"]), 1)

    def test_tool_answer_is_returned_not_discarded(self):
        tool_result = {"response": "Shipped.", "tool_calls": [{"tool": "get_order_status", "input": {}, "output": {}}],
                       "tool_rounds": 1}
        c = controller(0.1, [tool_result])  # low retrieval confidence must not trigger a retry
        out = c.query("where is ORD-1001?")
        self.assertEqual(out["answer"], "Shipped.")
        self.assertEqual(out["hops"], 2)
        self.assertEqual(len(c.generator.prompts), 1)

    def test_low_confidence_retries_then_answers(self):
        answers = [{"response": f"attempt {i}", "tool_calls": [], "tool_rounds": 0} for i in range(3)]
        c = controller(0.2, answers, max_retries=2)
        out = c.query("refund?")
        self.assertEqual(out["answer"], "attempt 2")
        self.assertEqual(out["retrieval_retries"], 2)
        self.assertEqual(len(c.retriever.queries), 3)
        self.assertTrue(c.retriever.queries[1].startswith("Rephrase and improve"))

    def test_generation_always_answers_the_original_question(self):
        answers = [{"response": "x", "tool_calls": [], "tool_rounds": 0} for _ in range(3)]
        c = controller(0.2, answers)
        c.query("How long do refunds take?")
        for prompt in c.generator.prompts:
            self.assertIn("User: How long do refunds take?", prompt)
            self.assertNotIn("User: Rephrase and improve", prompt)

    def test_generator_error_is_surfaced(self):
        c = controller(0.9, [{"response": "fallback", "tool_calls": [], "tool_rounds": 0, "error": "boom"}])
        self.assertEqual(c.query("x")["error"], "boom")


if __name__ == "__main__":
    unittest.main()
