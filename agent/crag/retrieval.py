"""
Hybrid retrieval: dense vectors (semantic) + BM25 (exact keywords such as "$5.99" or "PCI-DSS"),
fused with reciprocal rank fusion, then diversified with MMR.

BM25 runs over the same knowledge-base chunks that are indexed in the vector store (matched by
chunk id). With a much larger corpus, use the vector store's sparse vectors instead.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Callable

import numpy as np
from langchain_core.vectorstores.utils import maximal_marginal_relevance

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how i if in is it its me my of on or our "
    "the their this to was what when where which who will with you your".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class BM25Index:
    """Okapi BM25 over a fixed list of documents ({"id", "text", ...})."""

    def __init__(self, docs: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self._tf = [Counter(tokenize(d["text"])) for d in docs]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = (sum(self._len) / len(self._len)) if docs else 0.0
        df = Counter(term for tf in self._tf for term in tf)
        n = len(docs)
        self._idf = {term: math.log((n - freq + 0.5) / (freq + 0.5) + 1.0) for term, freq in df.items()}

    def search(self, query: str, top_k: int = 10) -> list[tuple[dict[str, Any], float]]:
        terms = tokenize(query)
        scored = []
        for doc, tf, length in zip(self.docs, self._tf, self._len):
            score = 0.0
            for term in terms:
                freq = tf.get(term, 0)
                if freq:
                    norm = freq + self.k1 * (1 - self.b + self.b * length / (self._avg or 1.0))
                    score += self._idf[term] * freq * (self.k1 + 1) / norm
            if score > 0:
                scored.append((doc, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


class HybridRetriever:
    def __init__(self, vector_store: Any, embedder: Any, chunks: list[dict[str, Any]],
                 hyde_fn: Callable[[str], str] | None = None,
                 rerank_fn: Callable[[str, list[dict], int], list[dict]] | None = None):
        """vector_store: rag.retrieval.vector_store.VectorStore; embedder: LangChain Embeddings;
        chunks: the indexed chunks (rag.retrieval.index_sample_docs.build_chunks)."""
        self.vector_store = vector_store
        self.embedder = embedder
        self.chunks = {c["id"]: c for c in chunks}
        self.bm25 = BM25Index(chunks)
        self.hyde_fn = hyde_fn
        self.rerank_fn = rerank_fn

    def retrieve(self, query: str, top_k: int = 5, use_hyde: bool = False, fetch_k: int = 20,
                 mmr_lambda: float = 0.6) -> list[dict[str, Any]]:
        dense_text = self.hyde_fn(query) if (use_hyde and self.hyde_fn) else query
        query_embedding = self.embedder.embed_query(dense_text)
        dense = self.vector_store.query(query_embedding, top_k=fetch_k, include_values=True)
        sparse = self.bm25.search(query, fetch_k)  # keywords come from the literal query, never HyDE

        fused = reciprocal_rank_fusion([[d["id"] for d in dense], [doc["id"] for doc, _ in sparse]])[:fetch_k]
        by_id = {d["id"]: d for d in dense}
        dense_scores = {d["id"]: d.get("score", 0.0) for d in dense}
        bm25_scores = {doc["id"]: score for doc, score in sparse}
        candidates = []
        for doc_id, rrf in fused:
            source = by_id.get(doc_id) or self.chunks.get(doc_id)
            if source is None:
                continue
            candidates.append({
                "id": doc_id, "text": source["text"], "metadata": dict(source.get("metadata") or {}),
                "score": round(rrf, 6), "dense_score": dense_scores.get(doc_id),
                "bm25_score": round(bm25_scores[doc_id], 4) if doc_id in bm25_scores else None,
                "embedding": source.get("embedding"),
            })
        if not candidates:
            return []

        missing = [c for c in candidates if not c["embedding"]]
        if missing:  # BM25-only hits: embed them so MMR can compare all candidates
            for c, vector in zip(missing, self.embedder.embed_documents([c["text"] for c in missing])):
                c["embedding"] = vector
        order = maximal_marginal_relevance(np.asarray(query_embedding), [c["embedding"] for c in candidates],
                                           lambda_mult=mmr_lambda, k=min(fetch_k if self.rerank_fn else top_k,
                                                                         len(candidates)))
        selected = [candidates[i] for i in order]
        if self.rerank_fn:
            selected = self.rerank_fn(query, selected, top_k)
        return [{k: v for k, v in c.items() if k != "embedding"} for c in selected[:top_k]]
