"""
Retriever: dense search with optional HyDE, MMR diversification and reranking.

Returns matches in the vector-store shape: {"id", "text", "score", "metadata"}.
"""
from __future__ import annotations

import logging
from typing import Any, Callable

import numpy as np
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores.utils import maximal_marginal_relevance

from rag.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)

# rerank_fn(query, docs, top_k) -> docs, best first
RerankFn = Callable[[str, list[dict[str, Any]], int], list[dict[str, Any]]]

HYDE_PROMPT = (
    "Write a short, factual passage from an e-commerce help-centre article that answers the "
    "customer question below. Do not mention that the passage is hypothetical.\n\nQuestion: {query}"
)


class Retriever:
    def __init__(
        self,
        vector_store: VectorStore,
        embed_fn: Any,
        rerank_fn: RerankFn | None = None,
        hyde_llm: BaseChatModel | None = None,
        hyde_fn: Callable[[str], str] | None = None,
    ):
        """
        embed_fn: a LangChain Embeddings object, or any callable str -> list[float].
        hyde_fn: optional callable str -> str that replaces the HyDE LLM (tests, offline runs).
        """
        self.vector_store = vector_store
        self.embed_fn = embed_fn
        self.rerank_fn = rerank_fn
        self._hyde_llm = hyde_llm
        self.hyde_fn = hyde_fn

    def _embed(self, text: str) -> list[float]:
        if hasattr(self.embed_fn, "embed_query"):
            return self.embed_fn.embed_query(text)
        return self.embed_fn(text)

    def hyde_query(self, query: str) -> str:
        """Generate a hypothetical answer passage to search with (HyDE)."""
        if self.hyde_fn is not None:
            return self.hyde_fn(query)
        if self._hyde_llm is None:  # built lazily: no API key is needed unless HyDE is used
            from rag.models import build_chat_model, get_settings

            self._hyde_llm = build_chat_model(get_settings().hyde)
        return self._hyde_llm.invoke(HYDE_PROMPT.format(query=query)).text

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        use_hyde: bool = False,
        use_mmr: bool = False,
        use_rerank: bool = False,
        fetch_k: int = 20,
        mmr_lambda: float = 0.5,
    ) -> list[dict[str, Any]]:
        if use_rerank and self.rerank_fn is None:
            raise ValueError("use_rerank=True requires a rerank_fn")

        search_text = self.hyde_query(query) if use_hyde else query
        query_embedding = self._embed(search_text)
        candidates = self.vector_store.query(
            query_embedding,
            top_k=fetch_k if (use_mmr or use_rerank) else top_k,
            include_values=use_mmr,
        )

        if use_mmr and candidates:
            if all(c.get("embedding") for c in candidates):
                keep = fetch_k if use_rerank else top_k  # leave the reranker room to choose
                order = maximal_marginal_relevance(
                    np.asarray(query_embedding), [c["embedding"] for c in candidates],
                    lambda_mult=mmr_lambda, k=min(keep, len(candidates)),
                )
                candidates = [candidates[i] for i in order]
            else:
                logger.warning("MMR skipped: the vector store returned matches without embeddings")

        if use_rerank:
            candidates = self.rerank_fn(query, candidates, top_k)

        return [{k: v for k, v in c.items() if k != "embedding"} for c in candidates[:top_k]]
