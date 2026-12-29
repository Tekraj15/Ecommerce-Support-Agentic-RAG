"""
Service metrics interface. The agent reports through it; the default does nothing.
A Prometheus implementation is added if the pending metrics decision approves prometheus-client.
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
