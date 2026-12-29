"""
Load test: virtual customers run realistic sessions against a running agent service over SSE.

    python -m evals.load.run --url http://localhost:8000 --users 20 --duration 60 --gate

Start the agent with AGENT_RATE_LIMIT_PER_MINUTE=0 for load runs (three mock customers would
otherwise hit the per-customer limit). Targets (plan N7), checked with --gate:
    first event   p50 <= 1.5 s   (time until the first SSE event: the router's decision)
    transactional p95 <= 3 s     (order_status, product_stock, return_refund turns)
    knowledge     p95 <= 8 s
Offline runs (keyword router, offline knowledge) measure the service's own overhead, not model latency.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
import uuid
from collections import defaultdict
from typing import Any

import httpx

SESSIONS = [  # (weight, customer, turns)
    (3, "alice@example.com", ["where is ORD-1001?"]),
    (3, "bob@example.com", ["is the laptop pro in stock?"]),
    (3, "alice@example.com", ["How much does international shipping cost?"]),
    (2, "carl@example.com", ["I want to return my headphones", "no"]),
    (1, "alice@example.com", ["hello", "what is your refund policy?"]),
]
TARGETS = {"first_event_p50": 1.5, "transactional_p95": 3.0, "knowledge_p95": 8.0}
TRANSACTIONAL = {"order_status", "product_stock", "return_refund"}


async def turn(client: httpx.AsyncClient, url: str, customer: str, thread: str, text: str) -> dict[str, Any]:
    started = time.perf_counter()
    first, routes, error = None, [], None
    try:
        async with client.stream("POST", f"{url}/v1/chat", json={"message": text, "thread_id": thread},
                                 headers={"X-Customer-Email": customer, "Accept": "text/event-stream"}) as resp:
            if resp.status_code != 200:
                error = f"HTTP {resp.status_code}"
            else:
                event = None
                async for line in resp.aiter_lines():
                    if line.startswith("event: "):
                        event = line[7:]
                        if first is None:
                            first = time.perf_counter() - started
                    elif line.startswith("data: ") and event == "done":
                        routes = json.loads(line[6:]).get("routes", [])
                    elif line.startswith("data: ") and event == "error":
                        error = "error event"
    except httpx.HTTPError as exc:
        error = type(exc).__name__
    return {"seconds": time.perf_counter() - started, "first": first, "routes": routes, "error": error}


async def user(client, url: str, deadline: float, results: list, rng: random.Random) -> None:
    weights = [w for w, _, _ in SESSIONS]
    while time.perf_counter() < deadline:
        _, customer, turns = rng.choices(SESSIONS, weights=weights)[0]
        thread = f"load-{uuid.uuid4().hex[:12]}"
        for text in turns:
            results.append(await turn(client, url, customer, thread, text))


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))], 3)


def summarize(results: list[dict[str, Any]], elapsed: float) -> dict[str, Any]:
    ok = [r for r in results if not r["error"]]
    by_class = defaultdict(list)
    for r in ok:
        cls = "knowledge" if "knowledge" in r["routes"] else "transactional" if TRANSACTIONAL & set(r["routes"]) else "other"
        by_class[cls].append(r["seconds"])
    firsts = [r["first"] for r in ok if r["first"] is not None]
    summary = {
        "turns": len(results), "errors": len(results) - len(ok),
        "error_rate": round((len(results) - len(ok)) / len(results), 4) if results else None,
        "throughput_per_s": round(len(results) / elapsed, 2) if elapsed else None,
        "first_event_p50": pct(firsts, 0.5), "first_event_p95": pct(firsts, 0.95),
    }
    for cls in ("transactional", "knowledge", "other"):
        summary[f"{cls}_n"] = len(by_class[cls])
        summary[f"{cls}_p50"] = pct(by_class[cls], 0.5)
        summary[f"{cls}_p95"] = pct(by_class[cls], 0.95)
        summary[f"{cls}_p99"] = pct(by_class[cls], 0.99)
    return summary


def check_targets(summary: dict[str, Any]) -> dict[str, bool]:
    return {name: summary.get(name) is not None and summary[name] <= limit for name, limit in TARGETS.items()} | \
        {"no_errors": summary["errors"] == 0}


async def run(url: str, users: int, duration: float, seed: int) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    limits = httpx.Limits(max_connections=users * 2, max_keepalive_connections=users)
    async with httpx.AsyncClient(timeout=60, limits=limits) as client:
        started = time.perf_counter()
        deadline = started + duration
        await asyncio.gather(*(user(client, url, deadline, results, random.Random(seed + i)) for i in range(users)))
        elapsed = time.perf_counter() - started
    return summarize(results, elapsed)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--users", type=int, default=20)
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--gate", action="store_true")
    args = parser.parse_args(argv)
    summary = asyncio.run(run(args.url.rstrip("/"), args.users, args.duration, args.seed))
    print(f"Load test: {args.users} users for {args.duration:.0f}s against {args.url}\n")
    for key, value in summary.items():
        print(f"  {key:22} {value}")
    verdict = check_targets(summary)
    print("\n  targets: " + ", ".join(f"{k} {'ok' if v else 'MISSED'}" for k, v in verdict.items()))
    return 1 if args.gate and not all(verdict.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
