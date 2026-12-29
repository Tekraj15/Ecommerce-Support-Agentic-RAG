"""
Chat service: runs the graph for one conversation turn and turns the result into events.

Events (also the SSE event names):
    route      {"routes": [...]}                         as soon as the router has decided
    message    {"role": "assistant", "content": "..."}
    interrupt  {"type": "input", "slot": ..., "prompt": ...}   the bot is waiting for a detail
    done       {"thread_id", "routes", "citations", "awaiting_input", "handoff", "trace_id"}
    error      {"message": "..."}
"""
from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from agent.settings import AgentSettings

logger = logging.getLogger(__name__)

Event = dict[str, Any]


class ConfigurationError(RuntimeError):
    """The agent service cannot start with the current settings."""


class ThreadNotFound(LookupError):
    """No such thread for this customer (unknown, or owned by someone else)."""


class NoPendingInterrupt(RuntimeError):
    """Resume was called on a thread that is not waiting for input."""


class ThreadBusy(RuntimeError):
    """Another request on the same conversation is still running."""


class ChatService:
    def __init__(self, graph, checkpointer_kind: str = "memory", recursion_limit: int = 40, tracing=None,
                 metrics=None, store=None, lock_timeout_s: float = 10.0):
        from agent.metrics import NoMetrics
        from agent.observability import NoTracing

        self.graph = graph
        self.checkpointer_kind = checkpointer_kind
        self.recursion_limit = recursion_limit
        self.tracing = tracing or NoTracing()
        self.metrics = metrics or NoMetrics()
        self.store = store
        self.lock_timeout_s = lock_timeout_s
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    def _config(self, thread_id: str, customer: str | None) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id, "customer": customer},
                "recursion_limit": self.recursion_limit}

    @contextmanager
    def _exclusive(self, thread_id: str):
        """One run per conversation at a time (in this process; use a database lock across replicas)."""
        with self._locks_guard:
            lock = self._locks.setdefault(thread_id, threading.Lock())
            if len(self._locks) > 10_000:
                for key in [k for k, v in self._locks.items() if not v.locked() and k != thread_id]:
                    del self._locks[key]
        if not lock.acquire(timeout=self.lock_timeout_s):
            raise ThreadBusy(thread_id)
        try:
            yield
        finally:
            lock.release()

    def _snapshot(self, thread_id: str, customer: str | None):
        """The thread's state, or None if it doesn't exist. Raises ThreadNotFound for another owner."""
        snapshot = self.graph.get_state(self._config(thread_id, customer))
        if not snapshot.values:
            return None
        if snapshot.values.get("owner") != customer:
            raise ThreadNotFound(thread_id)
        return snapshot

    def send(self, thread_id: str, message: str, customer: str | None = None) -> Iterator[Event]:
        """A customer message. If the bot is waiting for a detail, the message answers it."""
        with self._exclusive(thread_id):
            snapshot = self._snapshot(thread_id, customer)
            if snapshot is not None and snapshot.interrupts:
                graph_input: Any = Command(resume=message)
            else:
                graph_input = {"messages": [HumanMessage(message)]}
                if snapshot is None:
                    graph_input["owner"] = customer
            yield from self._run(graph_input, thread_id, customer, snapshot, message)

    def resume(self, thread_id: str, value: Any, customer: str | None = None) -> Iterator[Event]:
        """A structured answer to a pending interrupt (buttons: confirmations and choices)."""
        with self._exclusive(thread_id):
            snapshot = self._snapshot(thread_id, customer)
            if snapshot is None:
                raise ThreadNotFound(thread_id)
            if not snapshot.interrupts:
                raise NoPendingInterrupt(thread_id)
            yield from self._run(Command(resume=value), thread_id, customer, snapshot, str(value))

    def _run(self, graph_input: Any, thread_id: str, customer: str | None, before, text: str) -> Iterator[Event]:
        config = self._config(thread_id, customer)
        seen = len(before.values.get("messages", [])) if before is not None else 0
        started = time.perf_counter()
        events: list[Event] = []
        with self.tracing.turn(thread_id, customer, text) as trace:
            config["callbacks"] = trace.callbacks
            try:
                for update in self.graph.stream(graph_input, config, stream_mode="updates"):
                    router_update = update.get("router") if isinstance(update, dict) else None
                    if router_update:
                        yield {"event": "route", "data": {"routes": router_update.get("turn_routes", [])}}
            except Exception:
                logger.exception("Graph run failed for thread %s", thread_id)
                self.metrics.turn([], time.perf_counter() - started, "error")
                trace.finish("", {"outcome": "error"})
                yield {"event": "error", "data": {"message": "Something went wrong. Please try again."}}
                return

            snapshot = self.graph.get_state(config)
            values = snapshot.values
            for msg in values.get("messages", [])[seen:]:
                if isinstance(msg, AIMessage):
                    events.append({"event": "message", "data": {"role": "assistant", "content": msg.text}})
            pending = snapshot.interrupts[0].value if snapshot.interrupts else None
            if pending is not None:
                events.append({"event": "interrupt", "data": pending})
            routes = values.get("turn_routes", [])
            outcome = "awaiting_input" if pending is not None else "ok"
            trace.finish("\n\n".join(e["data"]["content"] for e in events if e["event"] == "message"),
                         {"routes": routes, "outcome": outcome})
        self.metrics.turn(routes, time.perf_counter() - started, outcome)
        if trace.trace_id and self.store is not None:
            self.store.put(("traces",), thread_id, {"trace_id": trace.trace_id})
        events.append({"event": "done", "data": {
            "thread_id": thread_id,
            "routes": routes,
            "citations": values.get("citations", []),
            "awaiting_input": pending is not None,
            "handoff": bool(values.get("handoff_requested")),
            "trace_id": trace.trace_id,
        }})
        yield from events

    def get_thread(self, thread_id: str, customer: str | None = None) -> dict[str, Any]:
        snapshot = self._snapshot(thread_id, customer)
        if snapshot is None:
            raise ThreadNotFound(thread_id)
        messages = [{"role": "assistant" if isinstance(m, AIMessage) else "user", "content": m.text}
                    for m in snapshot.values.get("messages", []) if isinstance(m, (AIMessage, HumanMessage))]
        return {"thread_id": thread_id, "messages": messages,
                "interrupt": snapshot.interrupts[0].value if snapshot.interrupts else None}

    def record_feedback(self, thread_id: str, customer: str | None, rating: str, comment: str | None) -> dict[str, Any]:
        """Store a thumbs up/down for the conversation and attach it to the latest turn's trace."""
        from agent.memory import customer_key, now
        from agent.safety import mask_pii

        if self._snapshot(thread_id, customer) is None:
            raise ThreadNotFound(thread_id)
        trace = self.store.get(("traces",), thread_id) if self.store is not None else None
        trace_id = trace.value["trace_id"] if trace else None
        record = {"thread_id": thread_id, "customer": customer_key(customer) if customer else "anonymous",
                  "rating": rating, "comment": mask_pii(comment)[:1000] if comment else None,
                  "trace_id": trace_id, "at": now()}
        if self.store is not None:
            self.store.put(("feedback",), f"{thread_id}:{record['at']}", record)
        if trace_id:
            self.tracing.score(trace_id, "user_feedback", 1.0 if rating == "up" else 0.0, comment)
        return {"status": "recorded", "trace_id": trace_id}


def build_service(settings: AgentSettings):
    """Production wiring. Returns (service, close)."""
    if settings.auth_mode is None:
        raise ConfigurationError(
            "AGENT_AUTH_MODE is not set. Use AGENT_AUTH_MODE=jwt (bearer tokens signed with AGENT_JWT_SECRET), "
            "or dev for local development (customers identified by a spoofable X-Customer-Email header).")
    if settings.auth_mode == "jwt":
        from agent.auth import check_secret

        try:
            check_secret(settings.jwt_secret.get_secret_value() if settings.jwt_secret else None)
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc

    from agent.business_api import BusinessAPI
    from agent.graph.builder import build_graph
    from agent.graph.nodes import AgentDeps
    from agent.graph.routing import build_router
    from agent.knowledge import CorrectiveKnowledge, RAGKnowledge
    from agent.memory import open_persistence
    from rag.models import ModelConfigError

    try:
        router = build_router(settings.router_model, settings.router_fallback_model)
    except ModelConfigError as exc:
        raise ConfigurationError(f"Router model unavailable: {exc}. Set ROUTER_MODEL=keyword to run "
                                 f"offline (development only).") from exc

    business = BusinessAPI(settings.business_api_url, timeout=settings.business_api_timeout_s)
    knowledge = RAGKnowledge() if settings.knowledge_backend == "legacy" else \
        CorrectiveKnowledge(business, settings.kb_dir, offline=settings.knowledge_backend == "offline")
    from agent.metrics import NoMetrics, PrometheusMetrics
    from agent.observability import build_tracing
    from agent.safety import OutputGuard

    persistence = open_persistence(settings.database_url)
    metrics = PrometheusMetrics() if settings.metrics_enabled else NoMetrics()
    tracing = build_tracing()
    deps = AgentDeps(router=router, business=business, knowledge=knowledge, settings=settings,
                     guard=OutputGuard.default(settings.kb_dir), metrics=metrics)
    service = ChatService(build_graph(deps, persistence.saver, persistence.store), persistence.kind,
                          tracing=tracing, metrics=metrics, store=persistence.store,
                          lock_timeout_s=settings.thread_lock_timeout_s)
    if settings.auth_mode == "dev":
        logger.warning("AGENT_AUTH_MODE=dev: customers are identified by the X-Customer-Email header. "
                       "Development only; never expose this service publicly.")

    def close() -> None:
        tracing.shutdown()
        business.close()
        persistence.close()

    return service, close
