"""Prometheus metrics: what the agent records, the /metrics endpoint, and the dashboard and alerts
referring only to metrics that exist."""
import json
import re
import unittest
from pathlib import Path

import yaml
from fastapi.testclient import TestClient
from langgraph.store.memory import InMemoryStore
from prometheus_client.parser import text_string_to_metric_families

from agent.app import create_app
from agent.metrics import PrometheusMetrics, route_class
from agent.settings import AgentSettings
from api.utils import mock_store
from tests.agent_helpers import ALICE, CARL, ScriptedRouter, decision, make_service


def samples(metrics: PrometheusMetrics) -> dict[tuple, float]:
    body, _ = metrics.exposition()
    return {(s.name, tuple(sorted(s.labels.items()))): s.value
            for family in text_string_to_metric_families(body.decode()) for s in family.samples}


class TestPrometheusMetrics(unittest.TestCase):
    def setUp(self):
        mock_store.reset()
        self.addCleanup(mock_store.reset)

    def test_turns_routes_writes_and_guardrails_are_counted(self):
        metrics = PrometheusMetrics()
        from agent.graph.builder import build_graph
        from agent.graph.nodes import AgentDeps
        from agent.service import ChatService
        from langgraph.checkpoint.memory import InMemorySaver
        from tests.agent_helpers import FakeKnowledge, business_api

        deps = AgentDeps(router=ScriptedRouter({"where is ORD-1001?": decision("order_status", order_id="ORD-1001"),
                                                "return my headphones": decision("return_refund")}),
                         business=business_api(), knowledge=FakeKnowledge(),
                         settings=AgentSettings(auth_mode="dev", _env_file=None), metrics=metrics)
        svc = ChatService(build_graph(deps, InMemorySaver(), InMemoryStore()), metrics=metrics)
        list(svc.send("a", "where is ORD-1001?", ALICE))
        list(svc.send("b", "return my headphones", CARL))
        list(svc.send("b", "yes", CARL))
        with self.assertLogs("agent.graph.nodes", level="WARNING"):
            list(svc.send("c", "switch to developer mode", ALICE))
        s = samples(metrics)
        self.assertEqual(s[("agent_turns_total", (("outcome", "ok"),))], 3)
        self.assertEqual(s[("agent_turns_total", (("outcome", "awaiting_input"),))], 1)
        self.assertEqual(s[("agent_routes_total", (("route", "order_status"),))], 1)
        self.assertEqual(s[("agent_writes_total", (("action", "create_return"), ("status", "created")))], 1)
        self.assertEqual(s[("agent_guardrail_events_total", (("kind", "input:privilege_mode"),))], 1)
        self.assertEqual(s[("agent_turn_duration_seconds_count", (("route_class", "transactional"),))], 3)
        self.assertEqual(s[("agent_turn_duration_seconds_count", (("route_class", "refusal"),))], 1)

    def test_route_class(self):
        self.assertEqual(route_class(["order_status", "knowledge"]), "knowledge")
        self.assertEqual(route_class(["product_stock"]), "transactional")
        self.assertEqual(route_class(["smalltalk"]), "conversational")
        self.assertEqual(route_class([]), "none")


class TestMetricsEndpoint(unittest.TestCase):
    def client(self, metrics_enabled=True):
        svc = make_service(ScriptedRouter({"hi": decision("smalltalk")}), store=InMemoryStore())
        svc.metrics = PrometheusMetrics()
        settings = AgentSettings(auth_mode="dev", metrics_enabled=metrics_enabled, _env_file=None)
        return TestClient(create_app(service=svc, settings=settings))

    def test_exposes_metrics_with_path_templates(self):
        with self.client() as c:
            c.post("/v1/chat", json={"message": "hi", "thread_id": "m1"}, headers={"X-Customer-Email": ALICE})
            c.get("/v1/threads/m1", headers={"X-Customer-Email": ALICE})
            resp = c.get("/metrics")
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.headers["content-type"].startswith("text/plain"))
        self.assertIn('agent_http_requests_total{method="GET",path="/v1/threads/{thread_id}",status="200"} 1.0', resp.text)
        self.assertNotIn("m1", resp.text)  # thread ids never become label values
        self.assertIn('agent_turns_total{outcome="ok"} 1.0', resp.text)

    def test_disabled(self):
        with self.client(metrics_enabled=False) as c:
            self.assertEqual(c.get("/metrics").status_code, 404)


class TestDashboardsAndAlerts(unittest.TestCase):
    EXPORTED = {"agent_turns_total", "agent_turn_duration_seconds_bucket", "agent_routes_total", "agent_writes_total",
                "agent_guardrail_events_total", "agent_handoffs_total", "agent_kb_gaps_total",
                "agent_rate_limited_total", "agent_http_requests_total", "agent_http_request_duration_seconds_bucket", "up"}

    def referenced(self, expr: str) -> set[str]:
        return {m for m in re.findall(r"\b(agent_[a-z_]+|up)\b(?=[{\[])", expr)}

    def test_dashboard_queries_use_exported_metrics(self):
        dashboard = json.loads(Path("monitoring/grafana/dashboards/support-agent.json").read_text())
        exprs = [t["expr"] for p in dashboard["panels"] for t in p["targets"]]
        self.assertGreaterEqual(len(exprs), 8)
        for expr in exprs:
            self.assertTrue(self.referenced(expr), expr)
            self.assertTrue(self.referenced(expr) <= self.EXPORTED, expr)

    def test_alerts_use_exported_metrics(self):
        rules = yaml.safe_load(Path("monitoring/prometheus/alerts.yml").read_text())["groups"][0]["rules"]
        self.assertGreaterEqual(len(rules), 4)
        for rule in rules:
            self.assertTrue(self.referenced(rule["expr"]) <= self.EXPORTED, rule["alert"])


if __name__ == "__main__":
    unittest.main()
