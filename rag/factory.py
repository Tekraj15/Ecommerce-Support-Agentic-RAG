"""
Builds the production RAG pipeline (Pinecone + OpenAI embeddings + configured chat models).

Nothing here runs at import time, so the API can start without RAG credentials and
report the missing configuration per request instead of failing to boot.
"""
from __future__ import annotations

import os

from rag.agents.agentic_controller import AgenticRAGController
from rag.models import get_settings, missing_env_for


class RAGNotConfiguredError(RuntimeError):
    """Required RAG configuration (API keys) is missing."""


def missing_rag_config(use_hyde: bool = True) -> list[str]:
    s = get_settings()
    missing = {"PINECONE_API_KEY", "OPENAI_API_KEY"} - {k for k in os.environ if os.environ[k]}
    specs = [s.generator] + ([s.hyde] if use_hyde else [])
    missing |= {env for env in (missing_env_for(spec) for spec in specs) if env}
    return sorted(missing)


def build_rag_controller(index_name: str | None = None, use_hyde: bool = True,
                         tools: dict | None = None) -> AgenticRAGController:
    """tools: the generator's tool registry subset (default: all registered tools)."""
    missing = missing_rag_config(use_hyde)
    if missing:
        raise RAGNotConfiguredError("missing environment variables: " + ", ".join(missing))

    from rag.generation.generator import RAGGenerator
    from rag.retrieval.retriever import Retriever
    from rag.retrieval.vector_store import PineconeVectorStore, openai_embeddings

    embedder = openai_embeddings()
    store = PineconeVectorStore(index_name=index_name, embedder=embedder)
    return AgenticRAGController(Retriever(store, embedder), generator=RAGGenerator(tools=tools), use_hyde=use_hyde)
