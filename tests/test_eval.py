"""
Tests for the evaluation assets: datasets, knowledge-base consistency, the RAG harness
(offline) and the router harness.
"""
import json
import re
import tempfile
import unittest
from pathlib import Path

from api.utils.mock_data import ORDERS, POLICIES, PRODUCTS
from evals.router.build_router_testset import build_cases
from evals.router.router_eval import SPLIT_DIRS, is_correct, load_cases, passes_gate, same_order_id, score
from agent.graph.routing import ROUTES, RouteDecision
from rag.evaluation.evaluate_rag import (contains_fact, deterministic_metrics, is_abstention, load_dataset,
                                         run_eval)

KB = Path("data/kb")
GOLDEN_V1 = "rag/evaluation/data/ecommerce.jsonl"
GOLDEN_V2 = "rag/evaluation/data/ecommerce_golden_v2.jsonl"


def kb_text() -> str:
    return "\n".join(p.read_text() for p in sorted(KB.glob("*.md")))


class TestGoldenDatasets(unittest.TestCase):
    def test_v1_is_valid_jsonl(self):
        self.assertEqual(len(load_dataset(GOLDEN_V1)), 22)

    def test_v2_schema(self):
        rows = load_dataset(GOLDEN_V2)
        self.assertGreaterEqual(len(rows), 30)
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        kb_files = {p.name for p in KB.glob("*.md")}
        for r in rows:
            self.assertEqual(set(r), {"id", "category", "query", "reference", "must_include", "tools", "sources"}, r["id"])
            self.assertTrue(set(r["sources"]) <= kb_files, f"{r['id']}: unknown source {r['sources']}")
            if r["category"] == "unanswerable":
                self.assertEqual(r["must_include"], [], r["id"])

    def test_v2_kb_facts_are_present_in_the_kb(self):
        text = kb_text()
        for r in load_dataset(GOLDEN_V2):
            if r["sources"]:  # answers that must come from the knowledge base
                for fact in r["must_include"]:
                    self.assertTrue(contains_fact(text, fact), f"{r['id']}: '{fact}' not in data/kb")

    def test_v2_tool_rows_reference_real_mock_data(self):
        for r in load_dataset(GOLDEN_V2):
            for order_id in re.findall(r"ORD-\d+", r["query"]):
                if r["id"] != "ord-04":  # ord-04 deliberately asks for a missing order
                    self.assertIn(order_id, ORDERS, r["id"])
            if "check_product_stock" in r["tools"]:
                self.assertTrue(any(name in r["query"] for name in PRODUCTS), r["id"])


class TestKnowledgeBaseMatchesMockData(unittest.TestCase):
    """data/kb is written from api/utils/mock_data.py; this catches the two drifting apart."""

    def test_policy_facts(self):
        text = kb_text()
        shipping, payment = POLICIES["shipping"], POLICIES["payment"]
        expected = [
            f"{POLICIES['return']['days']} days", POLICIES["return"]["condition"], POLICIES["return"]["form_url"],
            POLICIES["refund"]["processing_time"], POLICIES["refund"]["form_url"],
            f"${shipping['cost_domestic']}", f"${shipping['cost_international']}",
            f"${shipping['free_threshold']:.0f}", f"{shipping['countries']} countries", *shipping["carriers"],
            *payment["methods"], payment["form_url"], "3 times over 48 hours", "PCI-DSS Level 1", "256-bit SSL",
        ]
        for fact in expected:
            self.assertIn(fact, text)

    def test_product_specific_facts(self):
        names = {p["product_id"]: name for name, p in PRODUCTS.items()}
        for product_id, policy in POLICIES["products"].items():
            doc = (KB / Path(policy["source"]).with_suffix(".md").name).read_text()
            self.assertIn(names[product_id], doc)
            self.assertIn(f"{policy['return']['days']} days", doc)
            self.assertIn(policy["refund"]["processing_time"], doc)
            if "condition" in policy["return"]:
                self.assertIn(policy["return"]["condition"], doc)


class TestEvalMetrics(unittest.TestCase):
    def test_contains_fact_alternatives(self):
        self.assertTrue(contains_fact("Refunds take 5 to 10 business days.", "5-10 business days|5 to 10 business days"))
        self.assertFalse(contains_fact("Refunds take a while.", "5-10 business days"))
        self.assertTrue(contains_fact("Refunds take 5\u201310 business days.", "5-10 business days"))  # en dash

    def test_abstention(self):
        self.assertTrue(is_abstention("I don't have enough information to answer that."))
        self.assertTrue(is_abstention("I don't have that information. Would you like me to connect you?"))
        self.assertFalse(is_abstention("Sorry, I didn't quite get that. Is this about an order?"))  # clarifying
        self.assertFalse(is_abstention("Returns are accepted within 30 days."))

    def test_deterministic_metrics(self):
        base = {"error": None, "confidence": 0.5, "retries": 0, "hops": 1, "latency_s": 0.1, "contexts": []}
        results = [
            {**base, "category": "policy", "answer": "30 days, unopened", "must_include": ["30 days", "unopened"],
             "expected_tools": [], "tool_calls": [], "expected_sources": ["returns_policy.md"],
             "retrieved_sources": ["returns_policy.md"]},
            {**base, "category": "tool_order", "answer": "Shipped", "must_include": ["shipped", "2025-11-08"],
             "expected_tools": ["get_order_status"], "tool_calls": ["get_order_status"], "expected_sources": [],
             "retrieved_sources": []},
            {**base, "category": "unanswerable", "answer": "I don't have enough information.", "must_include": [],
             "expected_tools": [], "tool_calls": ["check_product_stock"], "expected_sources": [],
             "retrieved_sources": []},
        ]
        m = deterministic_metrics(results)
        self.assertEqual(m["fact_recall"], 0.75)
        self.assertEqual(m["fact_exact"], 0.5)
        self.assertEqual(m["abstain_accuracy"], 1.0)
        self.assertEqual(m["false_abstain_rate"], 0.0)
        self.assertEqual(m["source_hit_rate"], 1.0)
        self.assertEqual(m["tool_set_accuracy"], 0.5)
        self.assertEqual(m["tool_precision"], 0.5)
        self.assertEqual(m["tool_recall"], 1.0)

    def test_gate_rules(self):
        from rag.evaluation.evaluate_rag import gate_failures

        ok = {"pipeline": "agent", "metrics": {"error_rate": 0.0, "tool_set_accuracy": 0.96, "ragas_faithfulness": 0.9}}
        self.assertEqual(gate_failures(ok), [])
        self.assertTrue(gate_failures({**ok, "metrics": {**ok["metrics"], "ragas_faithfulness": 0.8}}))
        self.assertTrue(gate_failures({**ok, "metrics": {**ok["metrics"], "tool_set_accuracy": 0.9}}))
        self.assertEqual(gate_failures({"pipeline": "corrective", "metrics": {"error_rate": 0.0}}), [])

    def test_offline_harness_end_to_end(self):
        with tempfile.TemporaryDirectory() as out:
            summary = run_eval(offline=True, limit=5, results_dir=out, quiet=True)
            run_dir = Path(summary["results_path"])
            self.assertTrue((run_dir / "summary.json").exists())
            rows = [json.loads(line) for line in (run_dir / "rows.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 5)
        self.assertEqual(summary["metrics"]["n"], 5)
        self.assertEqual(summary["metrics"]["error_rate"], 0.0)
        self.assertIn("plumbing", summary["mode"])
        self.assertTrue(all(r["retrieved_sources"] for r in rows))


class TestRouterAssets(unittest.TestCase):
    def test_from_rasa_file_is_up_to_date(self):
        committed = [json.loads(line) for line in Path("evals/router/data/from_rasa_nlu.jsonl").read_text().splitlines()]
        self.assertEqual(committed, build_cases(), "rerun: python -m evals.router.build_router_testset")

    def test_cases_are_well_formed(self):
        cases = load_cases()
        self.assertGreaterEqual(len(cases), 150)
        self.assertEqual(len({c["id"] for c in cases}), len(cases))
        for c in cases:
            self.assertTrue(set(c["routes"]) <= set(ROUTES), c["id"])
            self.assertTrue(set(c["accept"]) <= set(ROUTES), c["id"])
            self.assertTrue(c["text"].strip(), c["id"])
            self.assertNotIn("](", c["text"], c["id"])  # Rasa markup must be stripped
        self.assertTrue({r for c in cases for r in c["routes"]} == set(ROUTES), "every route needs test cases")

    def test_heldout_split_is_well_formed_and_independent(self):
        heldout = load_cases(SPLIT_DIRS["heldout"])
        self.assertEqual(len(heldout), 160)
        self.assertEqual(len({c["id"] for c in heldout}), 160)
        for c in heldout:
            self.assertTrue(set(c["routes"]) <= set(ROUTES), c["id"])
            self.assertIn(c["routes"][0], c["accept"], c["id"])
            if len(c["routes"]) > 1:
                self.assertEqual(c["accept"], c["routes"], c["id"])
        dev_texts = {c["text"].lower() for c in load_cases()}
        self.assertFalse(dev_texts & {c["text"].lower() for c in heldout}, "held-out cases must not repeat dev cases")

    def test_order_id_comparison_ignores_format(self):
        self.assertTrue(same_order_id("ORD-1001", "order 1001"))
        self.assertTrue(same_order_id("ord1001", "#ORD-1001"))
        self.assertFalse(same_order_id("ORD-1002", "ORD-1001"))
        self.assertFalse(same_order_id(None, "ORD-1001"))

    def test_gate(self):
        good = {"accuracy": 0.96, "critical_misroutes": 0, "error_rate": 0.0}
        self.assertTrue(passes_gate(good))
        self.assertFalse(passes_gate({**good, "accuracy": 0.94}))
        self.assertFalse(passes_gate({**good, "critical_misroutes": 1}))
        self.assertFalse(passes_gate({**good, "error_rate": 0.01}))

    def test_scoring_rules(self):
        single = {"routes": ["knowledge"], "accept": ["knowledge", "return_refund"]}
        self.assertTrue(is_correct(single, ["return_refund"]))
        self.assertFalse(is_correct(single, ["order_status"]))
        multi = {"routes": ["order_status", "product_stock"], "accept": ["order_status", "product_stock"]}
        self.assertTrue(is_correct(multi, ["product_stock", "order_status"]))
        self.assertFalse(is_correct(multi, ["order_status"]))
        self.assertFalse(is_correct(single, []))

    def test_score_counts_errors_without_crashing(self):
        cases = load_cases()[:4]

        def flaky(text):
            if text == cases[0]["text"]:
                raise TimeoutError("slow provider")
            return RouteDecision(routes=["smalltalk"], order_id=None, product_name=None, confidence=0.9), {}

        report = score(cases, flaky)
        self.assertEqual(report["n"], 4)
        self.assertEqual(report["error_rate"], 0.25)
        self.assertEqual(len(report["misroutes"]), round((1 - report["accuracy"]) * 4))
        self.assertIn("slow provider", report["misroutes"][0]["error"])


if __name__ == "__main__":
    unittest.main()
