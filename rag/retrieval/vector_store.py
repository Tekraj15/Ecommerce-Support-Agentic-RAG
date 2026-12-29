"""
Vector store adapters: Pinecone (production) and in-memory (tests, offline evaluation).

Every store returns matches in one shape:
    {"id": str, "text": str, "score": float, "metadata": dict, ["embedding": list[float]]}
"embedding" is present only when query(..., include_values=True).
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
from langchain_core.embeddings import Embeddings

DEFAULT_INDEX_NAME = "ecommerce-agentic-rag"
EMBEDDING_DIMENSIONS = {"text-embedding-3-large": 3072, "text-embedding-3-small": 1536}
_EMBED_BATCH = 100


def default_index_name() -> str:
    return os.getenv("PINECONE_INDEX_NAME", DEFAULT_INDEX_NAME)


def openai_embeddings(model: str | None = None) -> Embeddings:
    from langchain_openai import OpenAIEmbeddings

    from rag.models import get_settings

    return OpenAIEmbeddings(model=model or get_settings().embeddings)


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Read a field from a Pinecone response object or a plain dict."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    value = getattr(obj, name, None)
    if value is not None:
        return value
    try:
        return obj[name]
    except (KeyError, TypeError, IndexError):
        return default


class VectorStore:
    def add_documents(self, docs: list[dict[str, Any]]) -> None:
        raise NotImplementedError

    def query(self, query_embedding: list[float], top_k: int = 5, include_values: bool = False) -> list[dict[str, Any]]:
        raise NotImplementedError


class InMemoryVectorStore(VectorStore):
    """Brute-force cosine search. Uses a doc's precomputed "embedding" when present."""

    def __init__(self, embedder: Embeddings | None = None):
        self.vectors: list[dict[str, Any]] = []
        self._embedder = embedder

    def add_documents(self, docs: list[dict[str, Any]]) -> None:
        to_embed = [d for d in docs if "embedding" not in d]
        computed: dict[int, list[float]] = {}
        if to_embed:
            embedder = self._embedder or openai_embeddings()
            vectors = embedder.embed_documents([d["text"] for d in to_embed])
            computed = {id(d): v for d, v in zip(to_embed, vectors)}
        for doc in docs:
            self.vectors.append({
                "id": doc["id"],
                "embedding": list(doc["embedding"]) if "embedding" in doc else list(computed[id(doc)]),
                "metadata": dict(doc.get("metadata") or {}),
                "text": doc["text"],
            })

    def query(self, query_embedding: list[float], top_k: int = 5, include_values: bool = False) -> list[dict[str, Any]]:
        q = np.asarray(query_embedding, dtype=float)
        q_norm = np.linalg.norm(q) + 1e-8
        scored = []
        for v in self.vectors:
            e = np.asarray(v["embedding"], dtype=float)
            scored.append((float(np.dot(q, e) / (q_norm * (np.linalg.norm(e) + 1e-8))), v))
        scored.sort(reverse=True, key=lambda x: x[0])  # stable: ties keep insertion order
        results = []
        for score, v in scored[:top_k]:
            match = {"id": v["id"], "text": v["text"], "score": score, "metadata": dict(v["metadata"])}
            if include_values:
                match["embedding"] = list(v["embedding"])
            results.append(match)
        return results


class PineconeVectorStore(VectorStore):
    def __init__(self, index_name: str | None = None, embedder: Embeddings | None = None, api_key: str | None = None):
        from pinecone import Pinecone

        self.index_name = index_name or default_index_name()
        self._pc = Pinecone(api_key=api_key or os.getenv("PINECONE_API_KEY"))
        self.index = self._pc.Index(self.index_name)
        self._embedder = embedder

    @staticmethod
    def ensure_index(index_name: str, dimension: int, api_key: str | None = None,
                     cloud: str | None = None, region: str | None = None) -> bool:
        """Create a serverless cosine index if it does not exist. Returns True if created."""
        from pinecone import Pinecone, ServerlessSpec

        pc = Pinecone(api_key=api_key or os.getenv("PINECONE_API_KEY"))
        if pc.has_index(index_name):
            return False
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=cloud or os.getenv("PINECONE_CLOUD", "aws"),
                                region=region or os.getenv("PINECONE_REGION", "us-east-1")),
        )
        return True

    def add_documents(self, docs: list[dict[str, Any]]) -> None:
        embedder = self._embedder or openai_embeddings()
        for start in range(0, len(docs), _EMBED_BATCH):
            batch = docs[start:start + _EMBED_BATCH]
            values = embedder.embed_documents([d["text"] for d in batch])
            self.index.upsert(vectors=[
                {"id": d["id"], "values": v, "metadata": {**(d.get("metadata") or {}), "text": d["text"]}}
                for d, v in zip(batch, values)
            ])

    def query(self, query_embedding: list[float], top_k: int = 5, include_values: bool = False) -> list[dict[str, Any]]:
        response = self.index.query(vector=list(query_embedding), top_k=top_k,
                                    include_metadata=True, include_values=include_values)
        results = []
        for m in _field(response, "matches", []) or []:
            metadata = dict(_field(m, "metadata", {}) or {})
            match = {
                "id": _field(m, "id"),
                "text": metadata.pop("text", ""),  # the chunk text is stored in metadata at upsert time
                "score": float(_field(m, "score", 0.0) or 0.0),
                "metadata": metadata,
            }
            if include_values:
                match["embedding"] = list(_field(m, "values", []) or [])
            results.append(match)
        return results
