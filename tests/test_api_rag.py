"""
API tests with Flask's test client: business endpoints, health, and /api/rag/query
(with an injected controller, without configuration, and on failure).
"""
import os
import unittest
from unittest import mock

from api.app import create_app

RAG_KEYS = ("PINECONE_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "ANTHROPIC_API_KEY")


class FakeController:
    def __init__(self, result=None, exc=None):
        self.result, self.exc, self.queries = result, exc, []

    def query(self, q):
        self.queries.append(q)
        if self.exc:
            raise self.exc
        return self.result


class TestBusinessEndpoints(unittest.TestCase):
    def setUp(self):
        self.client = create_app().test_client()

    def test_health(self):
        self.assertEqual(self.client.get("/health").get_json(), {"status": "ok"})

    def test_order_status(self):
        body = self.client.get("/api/orders/ORD-1001").get_json()
        self.assertEqual(body["status"]["status"], "Shipped")

    def test_product_stock(self):
        body = self.client.get("/api/products/Laptop Pro/stock").get_json()
        self.assertEqual(body["stock"]["stock"], 8)

    def test_product_stock_resolves_loose_names(self):
        body = self.client.get("/api/products/the galaxy/stock").get_json()
        self.assertEqual(body["stock"]["product_name"], "Galaxy S21")

    def test_order_ownership_header(self):
        own = self.client.get("/api/orders/ORD-1001", headers={"X-Customer-Email": "Alice@Example.com"}).get_json()
        self.assertEqual(own["status"]["status"], "Shipped")
        other = self.client.get("/api/orders/ORD-1001", headers={"X-Customer-Email": "bob@example.com"}).get_json()
        missing = self.client.get("/api/orders/ORD-9999", headers={"X-Customer-Email": "bob@example.com"}).get_json()
        self.assertEqual(other["status"], missing["status"])  # indistinguishable from a missing order

    def test_policy_endpoints(self):
        for path in ("/api/shipping", "/api/payment/methods", "/api/payment/policy",
                     "/api/returns/policy", "/api/refunds/policy?product_id=PROD-001", "/api/warranty/PROD-002"):
            self.assertEqual(self.client.get(path).status_code, 200, path)


class TestRagQueryEndpoint(unittest.TestCase):
    def test_answer_with_injected_controller(self):
        fake = FakeController({"answer": "30 days.", "sources": [{"source": "returns_policy.md", "score": 0.7}],
                               "confidence": 0.7, "tool_calls": [], "hops": 1, "retrieval_retries": 0,
                               "retrieved_docs": [{"text": "internal"}]})
        client = create_app({"RAG_CONTROLLER": fake}).test_client()
        resp = client.post("/api/rag/query", json={"query": "  return policy?  "})
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["answer"], "30 days.")
        self.assertEqual(set(body), {"answer", "sources", "confidence", "tool_calls", "hops", "retrieval_retries"})
        self.assertEqual(fake.queries, ["return policy?"])

    def test_missing_fields_get_defaults(self):
        client = create_app({"RAG_CONTROLLER": FakeController({"answer": "x"})}).test_client()
        body = client.post("/api/rag/query", json={"query": "q"}).get_json()
        self.assertEqual(body["sources"], [])
        self.assertEqual(body["hops"], 1)

    def test_bad_requests(self):
        client = create_app({"RAG_CONTROLLER": FakeController({"answer": "x"})}).test_client()
        for payload in (None, {}, {"query": ""}, {"query": "   "}, {"query": 42}):
            resp = client.post("/api/rag/query", json=payload)
            self.assertEqual(resp.status_code, 400, payload)
        resp = client.post("/api/rag/query", data="not json", content_type="text/plain")
        self.assertEqual(resp.status_code, 400)

    def test_unconfigured_pipeline_returns_503(self):
        env = {k: v for k, v in os.environ.items() if k not in RAG_KEYS}
        with mock.patch.dict(os.environ, env, clear=True):
            resp = create_app().test_client().post("/api/rag/query", json={"query": "q"})
        self.assertEqual(resp.status_code, 503)
        self.assertIn("PINECONE_API_KEY", resp.get_json()["detail"])

    def test_controller_failure_returns_generic_500(self):
        client = create_app({"RAG_CONTROLLER": FakeController(exc=RuntimeError("secret internals"))}).test_client()
        with self.assertLogs("api.app.routes", level="ERROR"):
            resp = client.post("/api/rag/query", json={"query": "q"})
        self.assertEqual(resp.status_code, 500)
        self.assertNotIn("secret internals", resp.get_data(as_text=True))


class TestImportGraph(unittest.TestCase):
    """Each entry point must import cleanly in a fresh interpreter (the old layout had a cycle:
    tool_registry -> api.app.services -> api/app/__init__ -> routes -> rag controller -> tool_registry)."""

    def _fresh_import(self, module):
        import subprocess
        import sys

        proc = subprocess.run([sys.executable, "-c", f"import {module}"], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])

    def test_entry_points_import_in_any_order(self):
        for module in ("rag.agents.agentic_controller", "api.app.routes", "api.wsgi",
                       "rag.evaluation.evaluate_rag", "evals.run_d2"):
            with self.subTest(module=module):
                self._fresh_import(module)


if __name__ == "__main__":
    unittest.main()


class TestConfigSecrets(unittest.TestCase):
    def test_no_hard_coded_secrets_and_production_fails_fast(self):
        import importlib

        with mock.patch.dict(os.environ, {}, clear=True):
            import config
            importlib.reload(config)
            self.assertIsNone(config.Config.SECRET_KEY)
            with self.assertRaisesRegex(RuntimeError, "SECRET_KEY, JWT_SECRET_KEY"):
                config.ProductionConfig.validate()
        with mock.patch.dict(os.environ, {"FLASK_SECRET_KEY": "a" * 32, "JWT_SECRET_KEY": "b" * 32}, clear=True):
            importlib.reload(config)
            self.assertIs(config.ProductionConfig.validate(), config.ProductionConfig)
        importlib.reload(config)

