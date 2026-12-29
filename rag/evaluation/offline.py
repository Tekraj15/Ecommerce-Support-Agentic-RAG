"""
Offline stand-ins for running the RAG pipeline without API keys.

They exist to check plumbing (indexing, retrieval, augmentation, generation loop,
metrics) in tests and smoke runs. Scores produced with them are NOT quality numbers.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult

_TOKEN = re.compile(r"[a-z0-9$][a-z0-9.\-$]*")
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how i if in is it its me my of on or our "
    "the their this to was what when where which who will with you your".split()
)
_BLOCK = re.compile(r"\[Source \d+: (?P<source>[^\]]*)\]\n(?P<text>.*?)(?=\n\[Source \d+:|\n\nUser:|\Z)", re.S)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _tokens(text: str) -> list[str]:
    return [t.strip(".-") for t in _TOKEN.findall(text.lower()) if t.strip(".-") not in _STOPWORDS]


class HashingEmbedder(Embeddings):
    """Bag-of-words feature hashing into a fixed-size, L2-normalised vector."""

    def __init__(self, dimensions: int = 512):
        self.dimensions = dimensions

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        for tok in _tokens(text):
            digest = hashlib.md5(tok.encode("utf-8")).digest()
            vec[int.from_bytes(digest[:4], "little") % self.dimensions] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class ExtractiveFakeChatModel(BaseChatModel):
    """Answers with the first sentences of the context block that best overlaps the question.

    Never calls tools; bind_tools() returns the model unchanged.
    """

    max_sentences: int = 2

    @property
    def _llm_type(self) -> str:
        return "extractive-fake"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ExtractiveFakeChatModel":
        return self

    def _answer(self, prompt: str) -> str:
        question = prompt.rsplit("User:", 1)[-1].split("Assistant:", 1)[0]
        q_tokens = set(_tokens(question))
        best, best_overlap = None, 0
        for block in _BLOCK.finditer(prompt):
            lines = [ln for ln in block.group("text").splitlines() if ln.strip() and not ln.startswith("#")]
            body = " ".join(lines)
            overlap = len(q_tokens & set(_tokens(body)))
            if body and overlap > best_overlap:
                best, best_overlap = body, overlap
        if best is None:
            return "I don't have enough information to answer this."
        return " ".join(_SENTENCE_END.split(best)[: self.max_sentences])

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None,
                  **kwargs: Any) -> ChatResult:
        prompt = next((m.text for m in reversed(messages) if isinstance(m, HumanMessage)), "")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self._answer(prompt)))])


def build_offline_controller(kb_dir: str = "data/kb"):
    """The production controller wired to an in-memory index and the stand-ins above."""
    from rag.agents.agentic_controller import AgenticRAGController
    from rag.generation.generator import RAGGenerator
    from rag.retrieval.index_sample_docs import build_chunks
    from rag.retrieval.retriever import Retriever
    from rag.retrieval.vector_store import InMemoryVectorStore

    embedder = HashingEmbedder()
    store = InMemoryVectorStore(embedder=embedder)
    store.add_documents(build_chunks(kb_dir))
    return AgenticRAGController(
        Retriever(store, embedder),
        generator=RAGGenerator(llm=ExtractiveFakeChatModel()),
        use_hyde=False,
    )
