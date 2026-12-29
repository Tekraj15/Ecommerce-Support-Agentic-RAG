"""
Agentic RAG Controller: retrieval -> augmentation -> generation (with tools), plus a
self-correction loop that re-retrieves with a refined query when confidence is low.

Phase 0 keeps the original control flow and fixes its defects. The corrective-RAG
redesign (LLM graders, groundedness check) is Phase 2.
"""
from __future__ import annotations

import logging
import os
from typing import Any

from rag.augmentation.augmenter import RAGAugmenter
from rag.generation.generator import RAGGenerator
from rag.retrieval.retriever import Retriever

logger = logging.getLogger(__name__)


class AgenticRAGController:
    def __init__(
        self,
        retriever: Retriever,
        augmenter: RAGAugmenter | None = None,
        generator: RAGGenerator | None = None,
        confidence_threshold: float | None = None,
        max_retries: int = 2,
        top_k: int = 5,
        use_hyde: bool = True,
        use_mmr: bool = True,
    ):
        self.retriever = retriever
        self.augmenter = augmenter or RAGAugmenter()
        self.generator = generator or RAGGenerator()
        self.max_retries = max_retries
        self.top_k = top_k
        self.use_hyde = use_hyde
        self.use_mmr = use_mmr
        self.confidence_threshold = (
            confidence_threshold if confidence_threshold is not None
            else float(os.getenv("RAG_CONFIDENCE_THRESHOLD", "0.6"))
        )

    def query(self, user_query: str) -> dict[str, Any]:
        search_query = user_query
        for retry in range(self.max_retries + 1):
            docs = self.retriever.retrieve(search_query, top_k=self.top_k,
                                           use_hyde=self.use_hyde, use_mmr=self.use_mmr)
            # Answer the customer's question; only the *search* query is rewritten.
            augmented = self.augmenter.augment(user_query, docs)
            result = self.generator.generate([{"role": "user", "content": augmented["prompt"]}], use_tools=True)
            confidence = augmented["metadata"]["confidence"]

            if result.get("tool_calls"):
                # The generator already answered from the tool output.
                return self._build_result(result, augmented, docs, retry)

            if confidence < self.confidence_threshold and retry < self.max_retries:
                logger.info("Low confidence (%.2f), retry %d", confidence, retry + 1)
                top_text = docs[0].get("text", "")[:200] if docs else ""
                search_query = f"Rephrase and improve: '{user_query}' using partial context: {top_text}"
                continue

            return self._build_result(result, augmented, docs, retry)

        # Unreachable: the last iteration always returns. Kept as a typed safety net.
        return {"answer": "I couldn't find a reliable answer to your question.", "sources": [],
                "confidence": 0.0, "tool_calls": [], "hops": 0, "retrieval_retries": self.max_retries,
                "retrieved_docs": []}

    @staticmethod
    def _build_result(result: dict[str, Any], augmented: dict[str, Any], docs: list[dict[str, Any]],
                      retries: int) -> dict[str, Any]:
        out = {
            "answer": result["response"],
            "sources": augmented["metadata"]["sources"],
            "confidence": augmented["metadata"]["confidence"],
            "tool_calls": result.get("tool_calls", []),
            "hops": 1 + result.get("tool_rounds", 0),
            "retrieval_retries": retries,
            "retrieved_docs": docs,  # for evaluation
        }
        if result.get("error"):
            out["error"] = result["error"]
        return out
