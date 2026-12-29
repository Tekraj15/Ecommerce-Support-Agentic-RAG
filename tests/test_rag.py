"""
Tests for ingestion (loader, chunker), the in-memory vector store, the retriever and the augmenter.
"""
import json
import os
import tempfile
import unittest

from rag.augmentation.augmenter import RAGAugmenter
from rag.ingestion.chunker import DocumentChunker
from rag.ingestion.loader import DocumentLoader
from rag.retrieval.index_sample_docs import build_chunks
from rag.retrieval.retriever import Retriever
from rag.retrieval.vector_store import InMemoryVectorStore, PineconeVectorStore


class TestDocumentLoader(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        with open(os.path.join(d, "returns.md"), "w") as f:
            f.write("# Returns\n\nReturn within 30 days.")
        with open(os.path.join(d, "faq.json"), "w") as f:
            json.dump([{"text": "We ship to 50 countries.", "topic": "shipping"}, {"q": "no text field"}], f)
        with open(os.path.join(d, "products.csv"), "w") as f:
            f.write("name,stock\nLaptop Pro,8\n")
        with open(os.path.join(d, "ignored.bin"), "w") as f:
            f.write("binary")

    def tearDown(self):
        self.tmp.cleanup()

    def test_every_loader_returns_chunker_shaped_docs(self):
        docs = DocumentLoader(self.tmp.name).load_all()
        self.assertEqual({d["source"] for d in docs}, {"returns.md", "faq.json", "products.csv"})
        for doc in docs:
            self.assertIsInstance(doc["text"], str)
            self.assertTrue(doc["text"])
            self.assertEqual(doc["metadata"]["source"], doc["source"])

    def test_json_items_without_text_are_serialised(self):
        docs = DocumentLoader(self.tmp.name).load_json()
        self.assertIn("We ship to 50 countries.", [d["text"] for d in docs])
        self.assertTrue(any("no text field" in d["text"] for d in docs))

    def test_csv_rows_render_as_lines(self):
        (doc,) = DocumentLoader(self.tmp.name).load_csv()
        self.assertIn("name: Laptop Pro", doc["text"])

    def test_missing_directory_is_an_error(self):
        with self.assertRaises(FileNotFoundError):
            DocumentLoader(os.path.join(self.tmp.name, "nope"))


class TestDocumentChunker(unittest.TestCase):
    def test_chunk_text(self):
        self.assertEqual(DocumentChunker().chunk_text("This is a test document."), ["This is a test document."])

    def test_chunk_docs_keeps_source(self):
        chunks = DocumentChunker(chunk_size=40, chunk_overlap=0).chunk_docs(
            [{"text": "word " * 30, "source": "a.md"}])
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c["source"] == "a.md" for c in chunks))


class TestKnowledgeBaseChunks(unittest.TestCase):
    def test_kb_builds_with_stable_ids(self):
        chunks = build_chunks("data/kb")
        ids = [c["id"] for c in chunks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn("returns_policy_chunk0", ids)
        self.assertEqual(build_chunks("data/kb")[0]["id"], chunks[0]["id"])


def _store():
    # 2-d embeddings make the geometry easy to reason about.
    store = InMemoryVectorStore()
    store.add_documents([
        {"id": "a", "text": "Fjallraven Backpack specs", "embedding": [1.0, 0.0], "metadata": {"source": "a.md"}},
        {"id": "a2", "text": "Fjallraven Backpack specs (copy)", "embedding": [0.99, 0.01], "metadata": {"source": "a2.md"}},
        {"id": "b", "text": "Laptop under $1000", "embedding": [0.6, 0.8], "metadata": {"source": "b.md"}},
        {"id": "c", "text": "Returns and refund policy", "embedding": [0.0, 1.0], "metadata": {"source": "c.md"}},
    ])
    return store


class TestInMemoryVectorStore(unittest.TestCase):
    def test_query_shape_and_order(self):
        results = _store().query([1.0, 0.0], top_k=2)
        self.assertEqual([r["id"] for r in results], ["a", "a2"])
        self.assertEqual(set(results[0]), {"id", "text", "score", "metadata"})
        self.assertAlmostEqual(results[0]["score"], 1.0, places=5)

    def test_include_values(self):
        (match,) = _store().query([1.0, 0.0], top_k=1, include_values=True)
        self.assertEqual(match["embedding"], [1.0, 0.0])

    def test_embeds_docs_without_vectors(self):
        class FakeEmbedder:
            def embed_documents(self, texts):
                return [[float(len(t)), 1.0] for t in texts]

        store = InMemoryVectorStore(embedder=FakeEmbedder())
        store.add_documents([{"id": "x", "text": "abc"}])
        self.assertEqual(store.vectors[0]["embedding"], [3.0, 1.0])


class TestPineconeResultParsing(unittest.TestCase):
    def test_text_moves_from_metadata_to_top_level(self):
        store = PineconeVectorStore.__new__(PineconeVectorStore)  # skip the network client

        class FakeIndex:
            def query(self, **kwargs):
                return {"matches": [{"id": "1", "score": 0.42, "values": [0.1, 0.2],
                                     "metadata": {"text": "Return within 30 days.", "source": "r.md"}}]}

        store.index = FakeIndex()
        (match,) = store.query([0.1, 0.2], top_k=1, include_values=True)
        self.assertEqual(match["text"], "Return within 30 days.")
        self.assertEqual(match["metadata"], {"source": "r.md"})
        self.assertEqual(match["embedding"], [0.1, 0.2])


class TestRetriever(unittest.TestCase):
    def setUp(self):
        self.embed_fn = lambda text: [1.0, 0.0] if "Backpack" in text else [0.0, 1.0]
        self.retriever = Retriever(vector_store=_store(), embed_fn=self.embed_fn)

    def test_retrieve_top_k(self):
        results = self.retriever.retrieve("Fjallraven Backpack specs", top_k=2)
        self.assertEqual(len(results), 2)
        self.assertTrue(any("Backpack" in r["text"] for r in results))

    def test_accepts_langchain_embeddings_objects(self):
        class Emb:
            def embed_query(self, text):
                return [0.0, 1.0]

        (top,) = Retriever(_store(), Emb()).retrieve("refunds", top_k=1)
        self.assertEqual(top["id"], "c")

    def test_retrieve_with_hyde(self):
        seen = []
        retriever = Retriever(vector_store=_store(), embed_fn=self.embed_fn,
                              hyde_fn=lambda q: seen.append(q) or "Hypothetical Backpack specs")
        results = retriever.retrieve("bag", top_k=1, use_hyde=True)
        self.assertEqual(seen, ["bag"])
        self.assertEqual(results[0]["id"], "a")

    def test_mmr_prefers_diverse_results(self):
        plain = [r["id"] for r in self.retriever.retrieve("Backpack", top_k=2)]
        diverse = [r["id"] for r in self.retriever.retrieve("Backpack", top_k=2, use_mmr=True, mmr_lambda=0.3)]
        self.assertEqual(plain, ["a", "a2"])  # near-duplicates
        self.assertEqual(diverse[0], "a")
        self.assertNotEqual(diverse[1], "a2")

    def test_results_have_no_embeddings(self):
        for r in self.retriever.retrieve("Backpack", top_k=3, use_mmr=True):
            self.assertNotIn("embedding", r)

    def test_rerank_requires_a_function(self):
        with self.assertRaises(ValueError):
            self.retriever.retrieve("Backpack", use_rerank=True)

    def test_rerank_function_reorders(self):
        reverse = lambda query, docs, k: list(reversed(docs))[:k]
        retriever = Retriever(_store(), self.embed_fn, rerank_fn=reverse)
        results = retriever.retrieve("Backpack", top_k=2, use_rerank=True)
        self.assertEqual(len(results), 2)
        self.assertNotEqual(results[0]["id"], "a")


class TestAugmenter(unittest.TestCase):
    def test_reads_top_level_and_metadata_text(self):
        docs = [{"text": "Return within 30 days.", "score": 0.8, "metadata": {"source": "returns.md"}},
                {"score": 0.4, "metadata": {"text": "Refunds take 5-10 business days.", "source": "refund.md"}}]
        out = RAGAugmenter().augment("refund timing?", docs)
        self.assertIn("Return within 30 days.", out["prompt"])
        self.assertIn("Refunds take 5-10 business days.", out["prompt"])
        self.assertEqual([s["source"] for s in out["metadata"]["sources"]], ["returns.md", "refund.md"])
        self.assertAlmostEqual(out["metadata"]["confidence"], 0.6)

    def test_no_docs(self):
        out = RAGAugmenter().augment("anything", [])
        self.assertEqual(out["metadata"], {"sources": [], "confidence": 0.0})


if __name__ == "__main__":
    unittest.main()
