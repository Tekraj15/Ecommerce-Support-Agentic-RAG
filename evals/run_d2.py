"""
D2 model comparison: run every candidate in evals/candidates.yaml and print one table per tier.

    python -m evals.run_d2 --check                 # which candidates can run (keys, packages)?
    python -m evals.run_d2 --tier fast             # router eval for each fast-tier candidate
    python -m evals.run_d2 --tier strong --ragas   # live RAG eval for each strong-tier candidate
    python -m evals.run_d2 --tier all --limit 10   # quick pass over both tiers

The strong tier also needs PINECONE_API_KEY and OPENAI_API_KEY (retrieval and embeddings).
Results go to evals/results/d2_<tier>_<timestamp>.md (plus each harness's own detail files).
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

CANDIDATES_PATH = Path("evals/candidates.yaml")
RESULTS_DIR = Path("evals/results")

FAST_COLUMNS = ["gate", "heldout_accuracy", "critical_misroutes", "multi_route_accuracy", "macro_f1",
                "order_id_accuracy", "dev_accuracy", "latency_p95_s", "input_tokens", "output_tokens", "error_rate"]
STRONG_COLUMNS = ["fact_recall", "fact_exact", "abstain_accuracy", "source_hit_rate", "tool_set_accuracy",
                  "latency_p95_s", "error_rate", "ragas_faithfulness", "ragas_answer_relevancy"]


def load_candidates(path: Path = CANDIDATES_PATH) -> dict[str, list[str]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {tier: list(data.get(tier) or []) for tier in ("fast", "strong")}


def readiness(spec: str, tier: str) -> str | None:
    """Why a candidate cannot run, or None if it can."""
    import os

    from rag.models import ModelConfigError, missing_env_for, missing_package_for

    try:
        package, key_env = missing_package_for(spec), missing_env_for(spec)
    except ModelConfigError as e:
        return str(e)
    problems = []
    if package:
        problems.append(f"package {package} not installed")
    if key_env:
        problems.append(f"{key_env} not set")
    if tier == "strong":
        problems += [f"{k} not set" for k in ("PINECONE_API_KEY", "OPENAI_API_KEY") if not os.getenv(k)]
    return "; ".join(dict.fromkeys(problems)) or None


def _cell(value) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def run_fast(candidates: list[str], limit: int | None) -> list[tuple[str, dict | None, str | None]]:
    """Router candidates: scored on the held-out split (gate) and the dev split (reference)."""
    from evals.router.router_eval import SPLIT_DIRS, load_cases, make_router, passes_gate, score

    splits = {name: load_cases(path) for name, path in SPLIT_DIRS.items()}
    if limit:
        splits = {name: cases[:limit] for name, cases in splits.items()}
    rows = []
    for spec in ["keyword"] + candidates:
        reason = None if spec == "keyword" else readiness(spec, "fast")
        if reason:
            rows.append((spec, None, reason))
            continue
        router = make_router(spec)
        heldout, dev = score(splits["heldout"], router), score(splits["dev"], router)
        metrics = {**heldout, "heldout_accuracy": heldout["accuracy"], "dev_accuracy": dev["accuracy"],
                   "gate": "PASS" if passes_gate(heldout) else "FAIL",
                   "input_tokens": heldout["input_tokens"] + dev["input_tokens"],
                   "output_tokens": heldout["output_tokens"] + dev["output_tokens"]}
        rows.append((spec, metrics, None))
    return rows


def run_strong(candidates: list[str], limit: int | None, ragas: bool) -> list[tuple[str, dict | None, str | None]]:
    from rag.evaluation.evaluate_rag import run_eval

    rows = []
    for spec in candidates:
        reason = readiness(spec, "strong")
        if reason:
            rows.append((spec, None, reason))
            continue
        summary = run_eval(generator_model=spec, limit=limit, ragas=ragas, label=f"d2_{spec}", quiet=True)
        rows.append((spec, summary["metrics"], None))
    return rows


def table(rows: list[tuple[str, dict | None, str | None]], columns: list[str]) -> str:
    lines = ["| model | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
    for spec, metrics, reason in rows:
        if metrics is None:
            lines.append(f"| {spec} | skipped: {reason} |" + " |" * (len(columns) - 1))
        else:
            lines.append(f"| {spec} | " + " | ".join(_cell(metrics.get(c)) for c in columns) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tier", choices=["fast", "strong", "all"], default="fast")
    parser.add_argument("--check", action="store_true", help="only report which candidates can run")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ragas", action="store_true", help="add Ragas metrics to the strong tier")
    args = parser.parse_args(argv)

    load_dotenv()
    candidates = load_candidates()
    tiers = ["fast", "strong"] if args.tier == "all" else [args.tier]

    if args.check:
        for tier in tiers:
            print(f"{tier}:")
            for spec in candidates[tier]:
                reason = readiness(spec, tier)
                print(f"  {spec:38} {'ready' if not reason else 'not ready: ' + reason}")
        return 0

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for tier in tiers:
        if tier == "fast":
            md = table(run_fast(candidates["fast"], args.limit), FAST_COLUMNS)
            note = ("Gate: held-out accuracy >= 0.95 and 0 critical misroutes (transactional request sent to "
                    "knowledge/smalltalk/out_of_scope). keyword = offline dev router, tuned on the dev split.")
        else:
            md = table(run_strong(candidates["strong"], args.limit, args.ragas), STRONG_COLUMNS)
            note = "Live RAG eval on rag/evaluation/data/ecommerce_golden_v2.jsonl."
        report = f"# D2 {tier} tier ({stamp})\n\n{note}\n\n{md}\n"
        out = RESULTS_DIR / f"d2_{tier}_{stamp}.md"
        out.write_text(report, encoding="utf-8")
        print(report)
        print(f"Saved: {out}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
