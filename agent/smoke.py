"""
Smoke test for a running agent service. It runs next to the service, so private deployments can use it:

    fly ssh console -a <agent app> -C "python -m agent.smoke"
    docker compose exec agent-api python -m agent.smoke

Checks health, authentication, an order lookup through the platform API and, with a database
configured, that the conversation was saved there. --knowledge adds one question answered from the
knowledge base. Needs AGENT_AUTH_MODE=jwt; with live models it makes a few paid model calls.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

from agent.auth import mint_token

CUSTOMER = "alice@example.com"   # mock customer; owns ORD-1001


def call(base: str, path: str, token: str | None = None, body: dict | None = None) -> tuple[int, dict]:
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})}
    request = urllib.request.Request(base + path, json.dumps(body).encode() if body else None, headers)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as exc:
        return exc.code, {}


def run(base: str, knowledge: bool = False) -> list[tuple[str, bool]]:
    token = mint_token(CUSTOMER, os.getenv("AGENT_JWT_SECRET", ""), 5,
                       os.getenv("AGENT_JWT_ISSUER") or None, os.getenv("AGENT_JWT_AUDIENCE") or None)
    expected = "postgres" if os.getenv("AGENT_DATABASE_URL") else "memory"
    question = {"message": "Where is my order ORD-1001?"}
    results = []

    status, health = call(base, "/health")
    results.append((f"healthy, conversations in {expected}", status == 200 and health.get("checkpointer") == expected))
    status, _ = call(base, "/v1/chat", "not-a-token", question)
    results.append(("a bad token is refused", status == 401))
    status, reply = call(base, "/v1/chat", None, question)
    results.append(("an anonymous customer sees no order", status == 200 and "shipped" not in reply.get("reply", "")))
    status, reply = call(base, "/v1/chat", token, question)
    results.append(("a signed-in customer sees their order", status == 200 and "shipped" in reply.get("reply", "")))
    status, thread = call(base, f"/v1/threads/{reply.get('thread_id', 'none')}", token)
    results.append(("the conversation was saved", status == 200 and len(thread.get("messages", [])) >= 2))
    if knowledge:
        status, reply = call(base, "/v1/chat", token, {"message": "What is your return policy?"})
        results.append(("a policy answer cites the knowledge base", status == 200 and bool(reply.get("citations"))))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke test a running agent service.")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--knowledge", action="store_true", help="also ask one knowledge-base question")
    args = parser.parse_args(argv)
    results = run(args.url.rstrip("/"), args.knowledge)
    for name, ok in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return 0 if all(ok for _, ok in results) else 1


if __name__ == "__main__":
    sys.exit(main())
