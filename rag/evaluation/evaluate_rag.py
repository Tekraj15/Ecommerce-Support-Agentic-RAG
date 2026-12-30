"""
RAG evaluation harness: the Phase 0 baseline and D2 strong-tier model comparisons.

    python -m rag.evaluation.evaluate_rag --offline     # no API keys: checks the plumbing only
    python -m rag.evaluation.evaluate_rag               # live: Pinecone + configured models
    python -m rag.evaluation.evaluate_rag --generator-model anthropic:claude-sonnet-5-6 --ragas
    python -m rag.evaluation.evaluate_rag --pipeline agent --offline   # whole agent, end to end

Pipelines (--pipeline, see rag/evaluation/pipelines.py): legacy (Phase 0 controller, default),
corrective (the agent's corrective-RAG pipeline) and agent (router + flows + knowledge).

Writes rows.jsonl and summary.json to rag/evaluation/results/<run-id>/.

Deterministic metrics (always computed):
  fact_recall          share of each row's must_include facts found in the answer
  fact_exact           share of rows whose answer contains every must_include fact
  abstain_accuracy     unanswerable rows where the answer declines to answer
  false_abstain_rate   answerable rows where the answer wrongly declines
  source_hit_rate      rows where an expected source document was retrieved
  tool_set_accuracy    rows whose called tools equal the expected tools
  tool_precision/recall, latency p50/p95, mean confidence / retries / hops, error_rate
Ragas metrics (--ragas, live runs): faithfulness, answer relevancy, context precision, context recall.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DATASET = "rag/evaluation/data/ecommerce_golden_v2.jsonl"
DEFAULT_RESULTS_DIR = "rag/evaluation/results"
DEFAULT_JUDGE_MODEL = "openai:gpt-5.4-mini"
ABSTAIN_RE = re.compile(
    r"(don'?t|do not) have (enough|that|this|any) information|(can'?t|cannot|couldn'?t|could not|unable to) "
    r"(find|answer|help with)|not (sure|able to)|no information",
    re.I,
)

logger = logging.getLogger("evaluate_rag")


def load_dataset(path: str) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{n}: invalid JSON ({e.msg})") from e
    return rows


def _stem(name: str) -> str:
    return Path(name).stem.lower()


_DASHES = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-"})


def _normalize(text: str) -> str:
    return " ".join(text.translate(_DASHES).lower().split())


def contains_fact(answer: str, fact: str) -> bool:
    """True if the answer contains the fact; "a|b" accepts either alternative. Dash variants
    ("5–10" vs "5-10") and whitespace are normalised."""
    text = _normalize(answer)
    return any(_normalize(alt) in text for alt in fact.split("|") if alt.strip())


def is_abstention(answer: str) -> bool:
    return bool(ABSTAIN_RE.search(answer))


def run_inference(controller: Any, rows: list[dict[str, Any]], quiet: bool = False) -> list[dict[str, Any]]:
    results = []
    for i, row in enumerate(rows, 1):
        start = time.perf_counter()
        try:
            res = controller.query(row["query"])
            error = res.get("error")
        except Exception as e:  # one failing row must not stop the run
            res, error = {}, f"{type(e).__name__}: {e}"
        latency = time.perf_counter() - start
        docs = res.get("retrieved_docs", [])
        results.append({
            "id": row.get("id", i),
            "category": row.get("category"),
            "query": row["query"],
            "answer": res.get("answer", ""),
            "reference": row.get("reference") or row.get("answer", ""),
            "must_include": row.get("must_include", []),
            "expected_tools": row.get("tools", []),
            "tool_calls": [t["tool"] for t in res.get("tool_calls", [])],
            "expected_sources": row.get("sources", []),
            "retrieved_sources": [(d.get("metadata") or {}).get("source", "") for d in docs],
            "contexts": [d.get("text", "") for d in docs],
            "confidence": res.get("confidence", 0.0),
            "retries": res.get("retrieval_retries", 0),
            "hops": res.get("hops", 0),
            "latency_s": round(latency, 3),
            "error": error,
        })
        if not quiet:
            status = "ERROR" if error else "ok"
            print(f"[{i}/{len(rows)}] {status:5} {latency:6.2f}s  {row['query'][:70]}", file=sys.stderr)
    return results


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))], 3)


def deterministic_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    ok = [r for r in results if not r["error"]]
    fact_rows = [r for r in results if r["must_include"]]
    unanswerable = [r for r in results if r["category"] == "unanswerable"]
    answerable_ok = [r for r in ok if r["category"] != "unanswerable"]
    source_rows = [r for r in results if r["expected_sources"]]
    tool_rows = [r for r in results if r["expected_tools"] or r["tool_calls"]]

    tp = sum(len(set(r["tool_calls"]) & set(r["expected_tools"])) for r in results)
    fp = sum(len(set(r["tool_calls"]) - set(r["expected_tools"])) for r in results)
    fn = sum(len(set(r["expected_tools"]) - set(r["tool_calls"])) for r in results)

    return {
        "n": n,
        "error_rate": round((n - len(ok)) / n, 4) if n else None,
        "fact_recall": _mean([sum(contains_fact(r["answer"], f) for f in r["must_include"]) / len(r["must_include"])
                              for r in fact_rows]),
        "fact_exact": _mean([float(all(contains_fact(r["answer"], f) for f in r["must_include"])) for r in fact_rows]),
        "abstain_accuracy": _mean([float(is_abstention(r["answer"])) for r in unanswerable]),
        "false_abstain_rate": _mean([float(is_abstention(r["answer"])) for r in answerable_ok]),
        "source_hit_rate": _mean([float(bool({_stem(s) for s in r["expected_sources"]}
                                              & {_stem(s) for s in r["retrieved_sources"] if s}))
                                  for r in source_rows]),
        "tool_set_accuracy": _mean([float(set(r["tool_calls"]) == set(r["expected_tools"])) for r in tool_rows]),
        "tool_precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
        "tool_recall": round(tp / (tp + fn), 4) if (tp + fn) else None,
        "latency_p50_s": _percentile([r["latency_s"] for r in results], 0.5),
        "latency_p95_s": _percentile([r["latency_s"] for r in results], 0.95),
        "mean_confidence": _mean([float(r["confidence"]) for r in ok]),
        "mean_retries": _mean([float(r["retries"]) for r in ok]),
        "mean_hops": _mean([float(r["hops"]) for r in ok]),
    }


def ragas_metrics(results: list[dict[str, Any]], judge_model: str) -> dict[str, float]:
    """LLM-judged metrics via Ragas. Needs the judge model's API key and OPENAI_API_KEY (embeddings)."""
    from ragas import EvaluationDataset, evaluate
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy

    from rag.models import build_chat_model
    from rag.retrieval.vector_store import openai_embeddings

    samples = [
        {"user_input": r["query"], "response": r["answer"], "retrieved_contexts": r["contexts"],
         "reference": r["reference"]}
        for r in results if r["contexts"] and not r["error"] and r["category"] != "unanswerable"
    ]
    if not samples:
        return {}
    outcome = evaluate(
        EvaluationDataset.from_list(samples),
        metrics=[Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall()],
        llm=build_chat_model(judge_model),
        embeddings=openai_embeddings(),
        show_progress=False,
    )
    frame = outcome.to_pandas()
    inputs = set(samples[0])
    return {f"ragas_{col}": round(float(frame[col].mean()), 4)
            for col in frame.columns if col not in inputs and frame[col].dtype.kind in "fi"}


GATE_FAITHFULNESS = 0.85
GATE_TOOL_ACCURACY = 0.95


def gate_failures(summary: dict[str, Any]) -> list[str]:
    """Plan §9 gates: no errors; Ragas faithfulness >= 0.85 when measured; tool-set accuracy >= 0.95
    for the end-to-end agent pipeline."""
    m, failures = summary["metrics"], []
    if m.get("error_rate"):
        failures.append(f"error_rate {m['error_rate']} > 0")
    faithfulness = m.get("ragas_faithfulness")
    if faithfulness is not None and faithfulness < GATE_FAITHFULNESS:
        failures.append(f"faithfulness {faithfulness} < {GATE_FAITHFULNESS}")
    if summary.get("pipeline") == "agent" and (m.get("tool_set_accuracy") or 0) < GATE_TOOL_ACCURACY:
        failures.append(f"tool_set_accuracy {m.get('tool_set_accuracy')} < {GATE_TOOL_ACCURACY}")
    return failures


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9.\-]+", "_", text).strip("_")[:60]


def run_eval(
    dataset: str = DEFAULT_DATASET,
    offline: bool = False,
    kb_dir: str = "data/kb",
    generator_model: str | None = None,
    hyde_model: str | None = None,
    use_hyde: bool = True,
    limit: int | None = None,
    ragas: bool = False,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    label: str | None = None,
    results_dir: str = DEFAULT_RESULTS_DIR,
    quiet: bool = False,
    pipeline: str = "legacy",
) -> dict[str, Any]:
    """Run one evaluation and return its summary. Raises RAGNotConfiguredError when keys are missing."""
    if generator_model:
        os.environ["GENERATOR_MODEL"] = generator_model
    if hyde_model:
        os.environ["HYDE_MODEL"] = hyde_model

    from rag.models import get_settings

    rows = load_dataset(dataset)[:limit] if limit else load_dataset(dataset)
    if pipeline in ("corrective", "agent"):
        from rag.evaluation.pipelines import AgentPipeline, CorrectivePipeline

        controller = CorrectivePipeline(offline) if pipeline == "corrective" else AgentPipeline(offline)
        s = get_settings()
        models = ({"generator": "offline:extractive-fake", "grader": "offline:lexical", "embeddings": "offline:hashing"}
                  if offline else {"generator": s.generator, "grader": s.grader, "hyde": s.hyde, "embeddings": s.embeddings})
        if pipeline == "agent":
            models["router"] = "keyword" if offline else os.getenv("ROUTER_MODEL", "openai:gpt-5.4-mini")
    elif offline:
        from rag.evaluation.offline import build_offline_controller

        controller = build_offline_controller(kb_dir)
        models = {"generator": "offline:extractive-fake", "hyde": None, "embeddings": "offline:hashing"}
    else:
        from rag.factory import build_rag_controller

        controller = build_rag_controller(use_hyde=use_hyde)
        s = get_settings()
        models = {"generator": s.generator, "hyde": s.hyde if use_hyde else None, "embeddings": s.embeddings}

    results = run_inference(controller, rows, quiet=quiet)
    metrics = deterministic_metrics(results)
    if ragas:
        if offline:
            logger.warning("--ragas ignored in offline mode")
        else:
            metrics.update(ragas_metrics(results, judge_model))

    run_id = (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + pipeline + "_"
              + _slug(label or models["generator"]))
    out_dir = Path(results_dir) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "run_id": run_id,
        "mode": "offline (plumbing check, not a quality score)" if offline else "live",
        "dataset": dataset,
        "pipeline": pipeline,
        "models": models,
        "metrics": metrics,
    }
    with open(out_dir / "rows.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["results_path"] = str(out_dir)
    return summary


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--offline", action="store_true", help="in-memory index + fake LLM; no API keys needed")
    parser.add_argument("--kb-dir", default="data/kb", help="knowledge base used by --offline")
    parser.add_argument("--generator-model", help="override $GENERATOR_MODEL, e.g. openai:gpt-5.4")
    parser.add_argument("--hyde-model", help="override $HYDE_MODEL")
    parser.add_argument("--no-hyde", action="store_true", help="disable HyDE query expansion")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ragas", action="store_true", help="add LLM-judged Ragas metrics (live only)")
    parser.add_argument("--judge-model", default=os.getenv("RAGAS_JUDGE_MODEL", DEFAULT_JUDGE_MODEL))
    parser.add_argument("--label", help="run label used in the results folder name")
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--pipeline", choices=["legacy", "corrective", "agent"], default="legacy")
    parser.add_argument("--gate", action="store_true", help="exit 1 if a plan §9 gate fails")
    args = parser.parse_args(argv)

    load_dotenv()
    logging.basicConfig(level=logging.WARNING)
    from rag.factory import RAGNotConfiguredError

    try:
        summary = run_eval(
            dataset=args.dataset, offline=args.offline, kb_dir=args.kb_dir,
            generator_model=args.generator_model, hyde_model=args.hyde_model, use_hyde=not args.no_hyde,
            limit=args.limit, ragas=args.ragas, judge_model=args.judge_model, label=args.label,
            results_dir=args.results_dir, quiet=args.quiet, pipeline=args.pipeline,
        )
    except RAGNotConfiguredError as e:
        print(f"Cannot run a live evaluation: {e}. Use --offline to check the plumbing without keys.",
              file=sys.stderr)
        return 2

    print(f"\nRAG evaluation, {summary['pipeline']} pipeline ({summary['mode']}): {summary['dataset']}")
    print(f"models: {summary['models']}")
    for key, value in summary["metrics"].items():
        print(f"  {key:22} {value if value is not None else 'n/a'}")
    print(f"results: {summary['results_path']}")
    if args.gate:
        failures = gate_failures(summary)
        print("gate: " + ("PASS" if not failures else "FAIL (" + "; ".join(failures) + ")"))
        return 1 if failures else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
