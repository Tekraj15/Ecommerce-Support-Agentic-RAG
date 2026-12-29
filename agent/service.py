"""
Chat service: runs the graph for one conversation turn and turns the result into events.

Events (also the SSE event names):
    route      {"routes": [...]}                         as soon as the router has decided
    message    {"role": "assistant", "content": "..."}
    interrupt  {"type": "input", "slot": ..., "prompt": ...}   the bot is waiting for a detail
    done       {"thread_id", "routes", "citations", "awaiting_input", "handoff"}
    error      {"message": "..."}
"""
from __future__ import annotations

import logging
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


class ChatService:
    def __init__(self, graph, checkpointer_kind: str = "memory", recursion_limit: int = 40):
        self.graph = graph
        self.checkpointer_kind = checkpointer_kind
        self.recursion_limit = recursion_limit

    def _config(self, thread_id: str, customer: str | None) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id, "customer": customer},
                "recursion_limit": self.recursion_limit}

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
        snapshot = self._snapshot(thread_id, customer)
        if snapshot is not None and snapshot.interrupts:
            graph_input: Any = Command(resume=message)
        else:
            graph_input = {"messages": [HumanMessage(message)]}
            if snapshot is None:
                graph_input["owner"] = customer
        yield from self._run(graph_input, thread_id, customer, snapshot)

    def resume(self, thread_id: str, value: Any, customer: str | None = None) -> Iterator[Event]:
        """A structured answer to a pending interrupt (Phase 2 uses this for confirmations)."""
        snapshot = self._snapshot(thread_id, customer)
        if snapshot is None:
            raise ThreadNotFound(thread_id)
        if not snapshot.interrupts:
            raise NoPendingInterrupt(thread_id)
        yield from self._run(Command(resume=value), thread_id, customer, snapshot)

    def _run(self, graph_input: Any, thread_id: str, customer: str | None, before) -> Iterator[Event]:
        config = self._config(thread_id, customer)
        seen = len(before.values.get("messages", [])) if before is not None else 0
        try:
            for update in self.graph.stream(graph_input, config, stream_mode="updates"):
                router_update = update.get("router") if isinstance(update, dict) else None
                if router_update:
                    yield {"event": "route", "data": {"routes": router_update.get("turn_routes", [])}}
        except Exception:
            logger.exception("Graph run failed for thread %s", thread_id)
            yield {"event": "error", "data": {"message": "Something went wrong. Please try again."}}
            return

        snapshot = self.graph.get_state(config)
        values = snapshot.values
        for msg in values.get("messages", [])[seen:]:
            if isinstance(msg, AIMessage):
                yield {"event": "message", "data": {"role": "assistant", "content": msg.text}}
        pending = snapshot.interrupts[0].value if snapshot.interrupts else None
        if pending is not None:
            yield {"event": "interrupt", "data": pending}
        yield {"event": "done", "data": {
            "thread_id": thread_id,
            "routes": values.get("turn_routes", []),
            "citations": values.get("citations", []),
            "awaiting_input": pending is not None,
            "handoff": bool(values.get("handoff_requested")),
        }}

    def get_thread(self, thread_id: str, customer: str | None = None) -> dict[str, Any]:
        snapshot = self._snapshot(thread_id, customer)
        if snapshot is None:
            raise ThreadNotFound(thread_id)
        messages = [{"role": "assistant" if isinstance(m, AIMessage) else "user", "content": m.text}
                    for m in snapshot.values.get("messages", []) if isinstance(m, (AIMessage, HumanMessage))]
        return {"thread_id": thread_id, "messages": messages,
                "interrupt": snapshot.interrupts[0].value if snapshot.interrupts else None}


def build_service(settings: AgentSettings):
    """Production wiring. Returns (service, close)."""
    if settings.auth_mode is None:
        raise ConfigurationError(
            "AGENT_AUTH_MODE is not set. Use AGENT_AUTH_MODE=dev for local development (customers are "
            "identified by a spoofable X-Customer-Email header). JWT auth arrives in Phase 3.")
    if settings.auth_mode == "jwt":
        raise ConfigurationError("AGENT_AUTH_MODE=jwt is not implemented yet (Phase 3). Use dev for now.")

    from agent.business_api import BusinessAPI
    from agent.graph.builder import build_graph
    from agent.graph.nodes import AgentDeps
    from agent.graph.routing import build_router
    from agent.knowledge import CorrectiveKnowledge, RAGKnowledge
    from agent.memory import open_persistence
    from rag.models import ModelConfigError

    try:
        router = build_router(settings.router_model)
    except ModelConfigError as exc:
        raise ConfigurationError(f"Router model unavailable: {exc}. Set ROUTER_MODEL=keyword to run "
                                 f"offline (development only).") from exc

    business = BusinessAPI(settings.business_api_url, timeout=settings.business_api_timeout_s)
    knowledge = RAGKnowledge() if settings.knowledge_backend == "legacy" else \
        CorrectiveKnowledge(business, settings.kb_dir, offline=settings.knowledge_backend == "offline")
    persistence = open_persistence(settings.database_url)
    deps = AgentDeps(router=router, business=business, knowledge=knowledge, settings=settings)
    service = ChatService(build_graph(deps, persistence.saver, persistence.store), persistence.kind)
    if settings.auth_mode == "dev":
        logger.warning("AGENT_AUTH_MODE=dev: customers are identified by the X-Customer-Email header. "
                       "Development only; never expose this service publicly.")

    def close() -> None:
        business.close()
        persistence.close()

    return service, close
