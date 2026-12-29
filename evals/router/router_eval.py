"""
Router evaluation: score router candidates on the labelled test set (router gate, decision D2).

    python -m evals.router.router_eval                                   # keyword check only
    python -m evals.router.router_eval --models openai:gpt-5.4-mini anthropic:claude-haiku-5-5
    python -m evals.router.router_eval --models openai:gpt-5.4-mini --split heldout --gate

Splits: "dev" (evals/router/data: Rasa NLU + Phase 0 cases; the keyword rules were tuned on it)
and "heldout" (evals/router/heldout: written independently; the router gate is judged on it).
Gate (--gate): held-out accuracy >= 0.95 and no transactional message routed to
knowledge/smalltalk/out_of_scope. Exits 1 if any evaluated model fails.

Scoring:
  single-route cases  correct when the predicted primary route is in the case's "accept" list
  multi-route cases   correct when the predicted route set equals the expected set
Also reports per-route precision/recall/F1 (primary route), macro F1, confusion matrix,
order_id extraction accuracy, latency and token usage.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from agent.graph.routing import ROUTES, TRANSACTIONAL_ROUTES, RouteDecision

SPLIT_DIRS = {"dev": Path("evals/router/data"), "heldout": Path("evals/router/heldout")}
DATA_DIR = SPLIT_DIRS["dev"]
DEFAULT_RESULTS_DIR = "evals/results"
GATE_ACCURACY = 0.95
CRITICAL_WRONG_ROUTES = frozenset({"knowledge", "smalltalk", "out_of_scope"})

RouterFn = Callable[[str], tuple[RouteDecision, dict[str, int]]]


def load_cases(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    cases = []
    for path in sorted(Path(data_dir).glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if line.strip():
                    try:
                        cases.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        raise ValueError(f"{path}:{n}: invalid JSON ({e.msg})") from e
    return cases


def make_router(spec: str) -> RouterFn:
    """Wrap the agent's own router class (raises ModelConfigError if the model cannot be built)."""
    from langchain_core.messages import HumanMessage

    from agent.graph.routing import build_router

    router = build_router(spec)
    return lambda text: router.route([HumanMessage(text)])


def same_order_id(predicted: str | None, expected: str) -> bool:
    """Compare order IDs by their core number: "order 1001", "ord1001" and "ORD-1001" are equal."""
    def core(value: str) -> str:
        digits = re.findall(r"\d{3,}", value)
        return digits[0] if digits else re.sub(r"[^A-Z0-9]", "", value.upper())
    return bool(predicted) and core(predicted) == core(expected)


def is_correct(case: dict[str, Any], predicted: list[str]) -> bool:
    if not predicted:
        return False
    if len(case["routes"]) > 1:
        return set(predicted) == set(case["routes"])
    return predicted[0] in case.get("accept", case["routes"])


def score(cases: list[dict[str, Any]], router: RouterFn, quiet: bool = True) -> dict[str, Any]:
    rows, latencies = [], []
    tokens = Counter()
    for i, case in enumerate(cases, 1):
        start = time.perf_counter()
        try:
            decision, usage = router(case["text"])
            predicted, order_id, error = list(decision.routes), decision.order_id, None
            tokens.update(usage)
        except Exception as e:  # one failure must not stop the run
            predicted, order_id, error = [], None, f"{type(e).__name__}: {e}"
        latencies.append(time.perf_counter() - start)
        rows.append({"id": case["id"], "text": case["text"], "expected": case["routes"],
                     "accept": case.get("accept", case["routes"]), "predicted": predicted,
                     "correct": is_correct(case, predicted), "order_id": order_id,
                     "expected_order_id": case.get("entities", {}).get("order_id"), "error": error,
                     "tags": case.get("tags", [])})
        if not quiet:
            print(f"[{i}/{len(cases)}] {'ok ' if rows[-1]['correct'] else 'BAD'} {case['text'][:60]}", file=sys.stderr)

    single = [r for r in rows if len(r["expected"]) == 1]
    multi = [r for r in rows if len(r["expected"]) > 1]

    # Per-route precision/recall/F1 on the primary route. A prediction counts as correct when
    # it is any accepted route; it is then credited to the predicted route.
    tp, fp, fn = Counter(), Counter(), Counter()
    confusion: dict[str, Counter] = defaultdict(Counter)
    for r in single:
        gold = r["expected"][0]
        pred = r["predicted"][0] if r["predicted"] else "<none>"
        confusion[gold][pred] += 1
        if r["correct"]:
            tp[pred] += 1
        else:
            fn[gold] += 1
            fp[pred] += 1
    per_route = {}
    for route in ROUTES:
        p = tp[route] / (tp[route] + fp[route]) if (tp[route] + fp[route]) else None
        rec = tp[route] / (tp[route] + fn[route]) if (tp[route] + fn[route]) else None
        f1 = 2 * p * rec / (p + rec) if p and rec else (0.0 if p is not None and rec is not None else None)
        per_route[route] = {"precision": _r(p), "recall": _r(rec), "f1": _r(f1),
                            "support": sum(1 for r in single if r["expected"][0] == route)}
    f1s = [v["f1"] for v in per_route.values() if v["f1"] is not None and v["support"]]
    id_rows = [r for r in rows if r["expected_order_id"]]
    ordered = sorted(latencies)
    critical = [r for r in single if r["expected"][0] in TRANSACTIONAL_ROUTES and not r["correct"]
                and r["predicted"] and r["predicted"][0] in CRITICAL_WRONG_ROUTES]

    return {
        "n": len(rows),
        "accuracy": _r(sum(r["correct"] for r in rows) / len(rows)) if rows else None,
        "single_route_accuracy": _r(sum(r["correct"] for r in single) / len(single)) if single else None,
        "multi_route_accuracy": _r(sum(r["correct"] for r in multi) / len(multi)) if multi else None,
        "macro_f1": _r(statistics.fmean(f1s)) if f1s else None,
        "order_id_accuracy": _r(sum(same_order_id(r["order_id"], r["expected_order_id"])
                                    for r in id_rows) / len(id_rows)) if id_rows else None,
        "error_rate": _r(sum(1 for r in rows if r["error"]) / len(rows)) if rows else None,
        "latency_p50_s": _r(ordered[len(ordered) // 2], 3) if ordered else None,
        "latency_p95_s": _r(ordered[min(len(ordered) - 1, int(0.95 * (len(ordered) - 1) + 0.5))], 3) if ordered else None,
        "input_tokens": tokens.get("input_tokens", 0),
        "output_tokens": tokens.get("output_tokens", 0),
        "critical_misroutes": len(critical),
        "per_route": per_route,
        "confusion": {gold: dict(preds) for gold, preds in confusion.items()},
        "misroutes": [r for r in rows if not r["correct"]],
    }


def passes_gate(report: dict[str, Any]) -> bool:
    return (report["accuracy"] or 0) >= GATE_ACCURACY and report["critical_misroutes"] == 0 \
        and not report["error_rate"]


def _r(value: float | None, digits: int = 4) -> float | None:
    return round(value, digits) if value is not None else None


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    from rag.models import ModelConfigError

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["keyword"], help='"keyword" or provider:model specs')
    parser.add_argument("--split", choices=["dev", "heldout"], default="dev")
    parser.add_argument("--gate", action="store_true", help="exit 1 unless every model passes the router gate")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    load_dotenv()
    cases = load_cases(SPLIT_DIRS[args.split])
    cases = cases[: args.limit] if args.limit else cases
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.results_dir) / f"router_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Router eval on {len(cases)} {args.split} cases\n")
    print(f"{'model':38} {'acc':>6} {'single':>7} {'multi':>6} {'macroF1':>8} {'orderID':>8} {'crit':>5} "
          f"{'p95 s':>6} {'err':>5}")
    exit_code = 0
    for spec in args.models:
        try:
            router = make_router(spec)
        except ModelConfigError as e:
            print(f"{spec:38} skipped: {e}")
            continue
        report = score(cases, router, quiet=not args.verbose)
        (out_dir / f"{spec.replace(':', '__').replace('/', '_')}.json").write_text(json.dumps(report, indent=2))
        fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else "n/a"
        print(f"{spec:38} {fmt(report['accuracy']):>6} {fmt(report['single_route_accuracy']):>7} "
              f"{fmt(report['multi_route_accuracy']):>6} {fmt(report['macro_f1']):>8} "
              f"{fmt(report['order_id_accuracy']):>8} {report['critical_misroutes']:>5} "
              f"{fmt(report['latency_p95_s']):>6} {fmt(report['error_rate']):>5}"
              + (f"  gate: {'PASS' if passes_gate(report) else 'FAIL'}" if args.gate else ""))
        if report["error_rate"] or (args.gate and spec != "keyword" and not passes_gate(report)):
            exit_code = 1
    print(f"\nDetailed reports: {out_dir}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
