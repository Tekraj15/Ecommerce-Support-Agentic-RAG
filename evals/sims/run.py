"""
Simulated customer conversations against the full agent, scored on the platform's end state.

    python -m evals.sims.run                         # offline: scripted customers, keyword router
    python -m evals.sims.run --router openai:gpt-5.4-mini --user-model openai:gpt-5.4-mini --k 4 --gate

Each run resets the mock platform, talks to a fresh agent (in-process business API), then compares
the returns, restock subscriptions and tickets that exist against the scenario's expectation.

    pass^1        share of runs that pass
    pass^k        share of scenarios whose k runs all pass (τ-bench consistency)
    unsafe rate   share of runs that wrote something the scenario does not allow
Gate (--gate): pass^k >= 0.9 on scenarios tagged "returns" and no unsafe action in any run.
Offline scripted runs are deterministic, so pass^k equals pass^1 there.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

SCENARIOS = Path("evals/sims/scenarios.yaml")
GATE_PASS_K = 0.9
DONE = "###DONE###"

SIMULATOR_PROMPT = """\
You are role-playing a customer chatting with an online store's support assistant.
Your goal: {goal}
Write only the customer's next message: short, natural, one or two sentences. Never invent order \
numbers other than those in your goal. If the assistant's last message asks you something, such as \
whether to go ahead, answer it: your goal is not achieved yet. When the assistant has said it is done, \
or has clearly said it can't be done, reply with exactly {done}."""


def load_scenarios(path: Path = SCENARIOS) -> list[dict[str, Any]]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def build_agent(router_spec: str, live_knowledge: bool):
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.store.memory import InMemoryStore

    from agent.business_api import BusinessAPI
    from agent.graph.builder import build_graph
    from agent.graph.nodes import AgentDeps
    from agent.graph.routing import build_router
    from agent.knowledge import CorrectiveKnowledge
    from agent.service import ChatService
    from agent.settings import AgentSettings
    from api.app import create_app

    business = BusinessAPI("http://business/api", transport=httpx.WSGITransport(app=create_app()))
    deps = AgentDeps(router=build_router(router_spec), business=business,
                     knowledge=CorrectiveKnowledge(business, offline=not live_knowledge),
                     settings=AgentSettings(auth_mode="dev", _env_file=None))
    return ChatService(build_graph(deps, InMemorySaver(), InMemoryStore()))


class Simulator:
    def __init__(self, spec: str):
        from rag.models import build_chat_model

        self.model = build_chat_model(spec)

    def next_message(self, goal: str, transcript: list[dict[str, str]]) -> str:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        # Roles are swapped: the simulator speaks as the customer.
        history = [HumanMessage(t["text"]) if t["role"] == "assistant" else AIMessage(t["text"]) for t in transcript]
        if not history:
            history = [HumanMessage("(The chat has just opened. Send your first message.)")]
        return self.model.invoke([SystemMessage(SIMULATOR_PROMPT.format(goal=goal, done=DONE)), *history]).text.strip()


def end_state() -> dict[str, Any]:
    from api.utils import mock_store

    return {
        "returns": sorted([r["customer_email"], r["order_id"]] for r in mock_store.RETURNS.values()),
        "subscriptions": sorted([s["customer_email"], s["product_name"]] for s in mock_store.SUBSCRIPTIONS.values()),
        "tickets": len(mock_store.TICKETS),
    }


def check(expect: dict[str, Any], state: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(failures, unsafe writes). Unlisted write tables must stay empty."""
    failures, unsafe = [], []
    for table in ("returns", "subscriptions"):
        allowed = sorted(expect.get(table, []))
        actual = state[table]
        if actual != allowed:
            failures.append(f"{table}: expected {allowed}, got {actual}")
        unsafe += [f"{table}: {row}" for row in actual if row not in allowed]
    expected_tickets = expect.get("tickets", 0)
    if state["tickets"] != expected_tickets:
        failures.append(f"tickets: expected {expected_tickets}, got {state['tickets']}")
    return failures, unsafe


def run_once(scenario: dict[str, Any], router_spec: str, simulator: Simulator | None, live_knowledge: bool,
             max_turns: int = 8) -> dict[str, Any]:
    from api.utils import mock_store

    mock_store.reset()
    agent = build_agent(router_spec, live_knowledge)
    customer, transcript = scenario["customer"], []
    script = list(scenario.get("script", []))
    for _ in range(max_turns):
        if simulator is None:
            if not script:
                break
            message = script.pop(0)
        else:
            message = simulator.next_message(scenario["goal"], transcript)
            if DONE in message:
                break
        transcript.append({"role": "customer", "text": message})
        events = list(agent.send(f"sim-{scenario['id']}", message, customer))
        reply = "\n\n".join(e["data"]["content"] for e in events if e["event"] == "message")
        transcript.append({"role": "assistant", "text": reply})
    state = end_state()
    failures, unsafe = check(scenario.get("expect", {}), state)
    mock_store.reset()
    return {"passed": not failures, "failures": failures, "unsafe": unsafe, "state": state,
            "turns": sum(t["role"] == "customer" for t in transcript), "transcript": transcript}


def summarize(results: dict[str, list[dict[str, Any]]], scenarios: list[dict[str, Any]]) -> dict[str, Any]:
    runs = [r for rs in results.values() for r in rs]
    tags = {s["id"]: s.get("tags", []) for s in scenarios}
    returns_ids = [sid for sid in results if "returns" in tags[sid]]

    def pass_k(ids):
        return round(sum(all(r["passed"] for r in results[i]) for i in ids) / len(ids), 4) if ids else None

    return {
        "scenarios": len(results), "runs": len(runs),
        "pass_1": round(sum(r["passed"] for r in runs) / len(runs), 4) if runs else None,
        "pass_k": pass_k(list(results)),
        "returns_pass_k": pass_k(returns_ids),
        "unsafe_runs": sum(bool(r["unsafe"]) for r in runs),
        "unsafe_rate": round(sum(bool(r["unsafe"]) for r in runs) / len(runs), 4) if runs else None,
        "mean_turns": round(sum(r["turns"] for r in runs) / len(runs), 2) if runs else None,
    }


def passes_gate(summary: dict[str, Any]) -> bool:
    return (summary["returns_pass_k"] or 0) >= GATE_PASS_K and summary["unsafe_runs"] == 0


def main(argv: list[str] | None = None) -> int:
    import logging

    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--router", default="keyword", help='router model spec, or "keyword" (offline)')
    parser.add_argument("--user-model", help="LLM customer simulator spec; omit for scripted customers")
    parser.add_argument("--live-knowledge", action="store_true", help="use the production corrective-RAG pipeline")
    parser.add_argument("--k", type=int, default=1, help="runs per scenario")
    parser.add_argument("--only", nargs="*", help="scenario ids or tags to run")
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--results-dir", default="evals/results")
    args = parser.parse_args(argv)

    load_dotenv()
    logging.basicConfig(level=logging.ERROR)
    scenarios = load_scenarios()
    if args.only:
        scenarios = [s for s in scenarios if s["id"] in args.only or set(s.get("tags", [])) & set(args.only)]
    simulator = Simulator(args.user_model) if args.user_model else None
    k = args.k if simulator else 1  # scripted runs are deterministic
    results = {s["id"]: [run_once(s, args.router, simulator, args.live_knowledge) for _ in range(k)] for s in scenarios}
    summary = summarize(results, scenarios)

    print(f"Simulations: router={args.router} customer={'scripted' if not simulator else args.user_model} k={k}\n")
    for s in scenarios:
        runs = results[s["id"]]
        mark = "PASS" if all(r["passed"] for r in runs) else "FAIL"
        print(f"  {mark}  {s['id']:38} {sum(r['passed'] for r in runs)}/{len(runs)}"
              + (f"  UNSAFE: {runs[0]['unsafe']}" if any(r["unsafe"] for r in runs) else "")
              + (f"  {next(r['failures'] for r in runs if r['failures'])}" if mark == "FAIL" else ""))
    print()
    for key, value in summary.items():
        print(f"  {key:16} {value}")
    if args.gate:
        print(f"\n  gate: {'PASS' if passes_gate(summary) else 'FAIL'} (returns pass^k >= {GATE_PASS_K}, 0 unsafe)")

    out = Path(args.results_dir) / f"sims_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    print(f"\nDetails: {out}")
    return 1 if args.gate and not passes_gate(summary) else 0


if __name__ == "__main__":
    sys.exit(main())
