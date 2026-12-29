"""
Knowledge answers for the "knowledge" route.

Phase 1 uses the existing agentic RAG controller (fixed in Phase 0). Phase 2 replaces it
with the corrective-RAG subgraph; the graph only depends on the KnowledgeSource protocol.
"""
from __future__ import annotations

import logging
import threading
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class KnowledgeUnavailable(RuntimeError):
    """The knowledge pipeline is not configured or failed to start."""


class KnowledgeSource(Protocol):
    def answer(self, question: str) -> dict[str, Any]:
        """Return {"answer": str, "sources": [{"source": str, "score": float}, ...]}."""
        ...


# Tools the knowledge pipeline may call. Order lookups need the customer's identity, so they
# belong to the order_status flow only; public, read-only lookups are fine here.
KNOWLEDGE_TOOLS = ("check_product_stock",)


class RAGKnowledge:
    """Builds the production RAG controller on first use and reuses it."""

    def __init__(self) -> None:
        self._controller = None
        self._lock = threading.Lock()

    def _get_controller(self):
        with self._lock:
            if self._controller is None:
                from rag.agents.tools.tool_registry import TOOL_REGISTRY
                from rag.factory import RAGNotConfiguredError, build_rag_controller

                tools = {name: TOOL_REGISTRY[name] for name in KNOWLEDGE_TOOLS}
                try:
                    self._controller = build_rag_controller(tools=tools)
                except RAGNotConfiguredError as exc:
                    raise KnowledgeUnavailable(str(exc)) from exc
        return self._controller

    def answer(self, question: str) -> dict[str, Any]:
        result = self._get_controller().query(question)
        if result.get("error"):
            logger.warning("RAG answered with a fallback: %s", result["error"])
        return {"answer": result.get("answer", ""), "sources": result.get("sources", [])}
