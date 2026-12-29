"""
Judges for corrective RAG: plan the search query, grade retrieved passages, and check that the
answer is grounded in them.

    LLMJudges      production: structured output from the grader-tier model (GRADER_MODEL)
    LexicalJudges  offline stand-in (tests, keyless development): word-overlap heuristics
"""
from __future__ import annotations

from typing import Any, Protocol, Sequence

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agent.crag.retrieval import tokenize


class QueryPlan(BaseModel):
    search_query: str = Field(description="Standalone search query for the help-centre knowledge base")
    use_hyde: bool = Field(description="True only for very short or vague questions")


class Grades(BaseModel):
    relevant: list[int] = Field(description="Numbers of the passages that help answer the question")
    reason: str = Field(description="One sentence on what is missing if nothing helps")


class Groundedness(BaseModel):
    grounded: bool = Field(description="True if every factual claim is supported by the passages")
    unsupported: list[str] = Field(description="Claims not supported by the passages")


PLAN_PROMPT = """\
Rewrite the customer's latest question as a standalone search query for an online store's \
help-centre knowledge base (returns, refunds, payments, shipping, warranties). Resolve references \
like "it" or "that one" from the conversation. Set use_hyde to true only when the question is very \
short or vague."""

GRADE_PROMPT = """\
You grade retrieved passages for a customer-support answer. Return the numbers of the passages that \
contain information that helps answer the question. A passage that is merely on the same topic but \
does not help answer it does not count. If none help, return an empty list and say what is missing."""

CHECK_PROMPT = """\
Check whether the answer is supported by the passages. Every factual claim (numbers, time limits, \
conditions, prices, names) must appear in or follow directly from the passages. Ignore greetings and \
offers to help. List any unsupported claims."""


def number_passages(docs: Sequence[dict[str, Any]]) -> str:
    return "\n\n".join(f"[{i}] ({(d.get('metadata') or {}).get('source', 'unknown')})\n{d['text']}"
                       for i, d in enumerate(docs, 1))


class Judges(Protocol):
    def plan(self, question: str, history: Sequence[str], feedback: str | None = None) -> QueryPlan: ...
    def grade(self, question: str, docs: Sequence[dict[str, Any]]) -> Grades: ...
    def check(self, answer: str, docs: Sequence[dict[str, Any]]) -> Groundedness: ...


class LLMJudges:
    def __init__(self, spec: str, model=None):
        from rag.models import build_chat_model, structured_output_method

        model = model if model is not None else build_chat_model(spec)
        method = structured_output_method(spec)
        kwargs = {"method": method} if method else {}
        self._plan = model.with_structured_output(QueryPlan, **kwargs)
        self._grade = model.with_structured_output(Grades, **kwargs)
        self._check = model.with_structured_output(Groundedness, **kwargs)

    def plan(self, question: str, history: Sequence[str], feedback: str | None = None) -> QueryPlan:
        parts = []
        if history:
            parts.append("Conversation so far:\n" + "\n".join(history))
        parts.append(f"Latest question: {question}")
        if feedback:
            parts.append(f"A previous search failed: {feedback}. Use different wording.")
        return self._plan.invoke([SystemMessage(PLAN_PROMPT), HumanMessage("\n\n".join(parts))])

    def grade(self, question: str, docs: Sequence[dict[str, Any]]) -> Grades:
        return self._grade.invoke([SystemMessage(GRADE_PROMPT),
                                   HumanMessage(f"Question: {question}\n\nPassages:\n{number_passages(docs)}")])

    def check(self, answer: str, docs: Sequence[dict[str, Any]]) -> Groundedness:
        return self._check.invoke([SystemMessage(CHECK_PROMPT),
                                   HumanMessage(f"Passages:\n{number_passages(docs)}\n\nAnswer: {answer}")])


class LexicalJudges:
    """Offline stand-in. Grades by shared content words; grounded if most answer words are in the passages."""

    def __init__(self, min_overlap: int = 2, grounded_ratio: float = 0.7):
        self.min_overlap = min_overlap
        self.grounded_ratio = grounded_ratio

    def plan(self, question: str, history: Sequence[str], feedback: str | None = None) -> QueryPlan:
        return QueryPlan(search_query=question, use_hyde=False)

    def grade(self, question: str, docs: Sequence[dict[str, Any]]) -> Grades:
        q = set(tokenize(question))
        relevant = [i for i, d in enumerate(docs, 1) if len(q & set(tokenize(d["text"]))) >= self.min_overlap]
        return Grades(relevant=relevant, reason="" if relevant else "no passage shares enough words with the question")

    def check(self, answer: str, docs: Sequence[dict[str, Any]]) -> Groundedness:
        words = set(tokenize(answer))
        context = set(tokenize(" ".join(d["text"] for d in docs)))
        unsupported = sorted(words - context)
        ratio = 1 - len(unsupported) / len(words) if words else 1.0
        return Groundedness(grounded=ratio >= self.grounded_ratio, unsupported=unsupported[:10])
