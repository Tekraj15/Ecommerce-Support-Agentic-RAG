"""
Augmenter: Combines query + retrieved docs into LLM-ready prompt.
"""
from typing import List, Dict, Any


def _doc_text(doc: Dict[str, Any]) -> str:
    # Retriever matches carry "text" at the top level; older Pinecone-shaped dicts kept it in metadata.
    return (doc.get("text") or (doc.get("metadata") or {}).get("text") or "").strip()


def _doc_source(doc: Dict[str, Any]) -> str:
    return (doc.get("metadata") or {}).get("source") or doc.get("source") or "Unknown"


class RAGAugmenter:
    def __init__(self):
        self.system_prompt = (
            "You are an expert e-commerce customer support agent. "
            "Use ONLY the provided context to answer user's queries. "
            "If unsure, say 'I don't have enough information.' "
            "Cite sources using [Source: X] format."
        )

    def augment(self, query: str, docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not docs:
            return {
                "prompt": f"{self.system_prompt}\n\nUser: {query}\nAssistant: I don't have enough information to answer this.",
                "metadata": {"sources": [], "confidence": 0.0}
            }

        # Format context with source + text
        context_blocks = []
        total_score = 0.0
        for i, doc in enumerate(docs):
            source = _doc_source(doc)
            score = doc.get("score", 0.0)
            total_score += score
            context_blocks.append(f"[Source {i+1}: {source}]\n{_doc_text(doc)}\n")

        context = "\n".join(context_blocks)
        avg_confidence = total_score / len(docs) if docs else 0.0

        prompt = f"""\
{self.system_prompt}

Context:
{context}

User: {query}
Assistant:"""

        metadata = {
            "sources": [
                {"source": _doc_source(d), "score": d.get("score", 0.0)}
                for d in docs
            ],
            "confidence": round(avg_confidence, 3)
        }

        return {"prompt": prompt, "metadata": metadata}
