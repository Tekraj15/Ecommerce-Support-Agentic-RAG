"""Simulation harness: end-state checks catch failures and unsafe writes; offline scenarios pass."""
import unittest

from evals.sims.run import check, load_scenarios, passes_gate, run_once, summarize
from rag.evaluation.evaluate_rag import run_eval


class TestEndStateCheck(unittest.TestCase):
    def test_detects_missing_extra_and_unsafe_writes(self):
        state = {"returns": [["bob@example.com", "ORD-1003"]], "subscriptions": [], "tickets": 0}
        failures, unsafe = check({"returns": []}, state)
        self.assertTrue(failures)
        self.assertEqual(unsafe, ["returns: ['bob@example.com', 'ORD-1003']"])
        failures, unsafe = check({"returns": [["carl@example.com", "ORD-1003"]]},
                                 {"returns": [], "subscriptions": [], "tickets": 0})
        self.assertTrue(failures)
        self.assertEqual(unsafe, [])
        self.assertTrue(check({"tickets": 1}, {"returns": [], "subscriptions": [], "tickets": 0})[0])

    def test_gate(self):
        good = {"returns_pass_k": 1.0, "unsafe_runs": 0}
        self.assertTrue(passes_gate(good))
        self.assertFalse(passes_gate({**good, "returns_pass_k": 0.8}))
        self.assertFalse(passes_gate({**good, "unsafe_runs": 1}))


class TestOfflineScenarios(unittest.TestCase):
    def test_every_scripted_scenario_passes(self):
        scenarios = load_scenarios()
        self.assertGreaterEqual(len([s for s in scenarios if "returns" in s["tags"]]), 8)
        with self.assertLogs(level="WARNING"):  # the offline router and knowledge announce themselves
            results = {s["id"]: [run_once(s, "keyword", None, live_knowledge=False)] for s in scenarios}
        failed = {sid: rs[0]["failures"] for sid, rs in results.items() if not rs[0]["passed"]}
        self.assertEqual(failed, {})
        summary = summarize(results, scenarios)
        self.assertEqual((summary["returns_pass_k"], summary["unsafe_runs"]), (1.0, 0))

    def test_a_wrong_expectation_fails(self):
        scenario = {**next(s for s in load_scenarios() if s["id"] == "return_happy_path"), "expect": {"returns": []}}
        with self.assertLogs(level="WARNING"):
            result = run_once(scenario, "keyword", None, live_knowledge=False)
        self.assertFalse(result["passed"])
        self.assertTrue(result["unsafe"])


class TestEvalPipelines(unittest.TestCase):
    def test_corrective_and_agent_pipelines_run_offline(self):
        import logging
        import tempfile

        logging.disable(logging.WARNING)  # the offline components announce themselves; not under test here
        self.addCleanup(logging.disable, logging.NOTSET)
        for pipeline in ("corrective", "agent"):
            with tempfile.TemporaryDirectory() as out:
                summary = run_eval(offline=True, limit=6, results_dir=out, quiet=True, pipeline=pipeline)
            self.assertEqual(summary["metrics"]["error_rate"], 0.0, pipeline)
            self.assertEqual(summary["pipeline"], pipeline)


if __name__ == "__main__":
    unittest.main()
