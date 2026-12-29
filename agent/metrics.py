"""
Service metrics. The agent reports through the Metrics interface:

    PrometheusMetrics  production (ShipNod decision: prometheus-client); exposed at GET /metrics
    NoMetrics          tests and AGENT_METRICS_ENABLED=false
    RecordingMetrics   in-memory, for tests

Prometheus metrics use their own registry and assume one worker process per registry (uvicorn's
default). With several worker processes, use prometheus_client's multiprocess mode.
"""
from __future__ import annotations

from typing import Protocol, Sequence


class Metrics(Protocol):
    def turn(self, routes: Sequence[str], seconds: float, outcome: str) -> None: ...
    def write(self, action: str, status: str) -> None: ...
    def guardrail(self, kind: str) -> None: ...
    def handoff(self, reason: str) -> None: ...
    def kb_gap(self) -> None: ...
    def rate_limited(self) -> None: ...
    def http(self, method: str, path: str, status: int, seconds: float) -> None: ...


class NoMetrics:
    def turn(self, routes: Sequence[str], seconds: float, outcome: str) -> None:
        pass

    def write(self, action: str, status: str) -> None:
        pass

    def guardrail(self, kind: str) -> None:
        pass

    def handoff(self, reason: str) -> None:
        pass

    def kb_gap(self) -> None:
        pass

    def rate_limited(self) -> None:
        pass

    def http(self, method: str, path: str, status: int, seconds: float) -> None:
        pass


TRANSACTIONAL = frozenset({"order_status", "product_stock", "return_refund"})


def route_class(routes: Sequence[str]) -> str:
    routes = set(routes)
    if not routes:
        return "none"
    if "safe_refusal" in routes:
        return "refusal"
    if "knowledge" in routes:
        return "knowledge"
    return "transactional" if routes & TRANSACTIONAL else "conversational"


class PrometheusMetrics:
    def __init__(self, registry=None):
        from prometheus_client import CollectorRegistry, Counter, Histogram

        self.registry = registry or CollectorRegistry()
        r = self.registry
        self._turns = Counter("agent_turns_total", "Conversation turns by outcome", ["outcome"], registry=r)
        self._turn_seconds = Histogram(
            "agent_turn_duration_seconds", "Time to complete a conversation turn", ["route_class"], registry=r,
            buckets=(0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 5, 8, 13, 20, 30))
        self._routes = Counter("agent_routes_total", "Routes chosen by the router", ["route"], registry=r)
        self._writes = Counter("agent_writes_total", "Platform writes (returns, subscriptions)", ["action", "status"],
                               registry=r)
        self._guardrails = Counter("agent_guardrail_events_total", "Guardrail blocks and removals", ["kind"], registry=r)
        self._handoffs = Counter("agent_handoffs_total", "Handoffs to a person", ["reason"], registry=r)
        self._kb_gaps = Counter("agent_kb_gaps_total", "Questions the knowledge base could not answer", registry=r)
        self._rate_limited = Counter("agent_rate_limited_total", "Requests refused by the rate limiter", registry=r)
        self._http = Counter("agent_http_requests_total", "HTTP requests", ["method", "path", "status"], registry=r)
        self._http_seconds = Histogram("agent_http_request_duration_seconds", "HTTP request latency", ["method", "path"],
                                       registry=r, buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 13, 30))

    def turn(self, routes, seconds, outcome):
        self._turns.labels(outcome).inc()
        self._turn_seconds.labels(route_class(routes)).observe(seconds)
        for route in routes:
            self._routes.labels(route).inc()

    def write(self, action, status):
        self._writes.labels(action, status).inc()

    def guardrail(self, kind):
        self._guardrails.labels(kind).inc()

    def handoff(self, reason):
        self._handoffs.labels(reason).inc()

    def kb_gap(self):
        self._kb_gaps.inc()

    def rate_limited(self):
        self._rate_limited.inc()

    def http(self, method, path, status, seconds):
        self._http.labels(method, path, str(status)).inc()
        self._http_seconds.labels(method, path).observe(seconds)

    def exposition(self) -> tuple[bytes, str]:
        from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

        return generate_latest(self.registry), CONTENT_TYPE_LATEST


class RecordingMetrics(NoMetrics):
    """In-memory metrics for tests and load-test reports."""

    def __init__(self) -> None:
        self.events: list[tuple] = []

    def turn(self, routes, seconds, outcome):
        self.events.append(("turn", tuple(routes), round(seconds, 4), outcome))

    def write(self, action, status):
        self.events.append(("write", action, status))

    def guardrail(self, kind):
        self.events.append(("guardrail", kind))

    def handoff(self, reason):
        self.events.append(("handoff", reason))

    def kb_gap(self):
        self.events.append(("kb_gap",))

    def rate_limited(self):
        self.events.append(("rate_limited",))

    def http(self, method, path, status, seconds):
        self.events.append(("http", method, path, status))
