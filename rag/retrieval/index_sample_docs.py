"""
Index the knowledge base into Pinecone.

    python -m rag.retrieval.index_sample_docs --dry-run          # load + chunk only, no keys needed
    python -m rag.retrieval.index_sample_docs --create-index     # create the index if missing, then upsert

The index name defaults to $PINECONE_INDEX_NAME or "ecommerce-agentic-rag", the same
default the API and the eval harness read from.
"""
import argparse
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv

from rag.ingestion.chunker import DocumentChunker
from rag.ingestion.loader import DocumentLoader
from rag.models import get_settings
from rag.retrieval.vector_store import EMBEDDING_DIMENSIONS, PineconeVectorStore, default_index_name

DEFAULT_KB_DIR = "data/kb"


def build_chunks(source_dir: str, chunk_size: int = 512, chunk_overlap: int = 50) -> List[Dict[str, Any]]:
    docs = DocumentLoader(source_dir).load_all()
    chunks = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap).chunk_docs(docs)
    for chunk in chunks:
        # Stable IDs (file stem + chunk number) make re-indexing an idempotent upsert.
        chunk["id"] = f"{Path(chunk['source']).stem}_chunk{chunk['chunk_id']}"
        chunk["metadata"] = {"source": chunk["source"], "chunk_id": chunk["chunk_id"]}
    return chunks


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-dir", default=DEFAULT_KB_DIR)
    parser.add_argument("--index-name", default=None, help="defaults to $PINECONE_INDEX_NAME or ecommerce-agentic-rag")
    parser.add_argument("--create-index", action="store_true", help="create a serverless index if it does not exist")
    parser.add_argument("--dry-run", action="store_true", help="load and chunk only; print what would be indexed")
    args = parser.parse_args(argv)

    load_dotenv()
    chunks = build_chunks(args.source_dir)
    sources = sorted({c["source"] for c in chunks})
    print(f"Loaded {len(sources)} documents -> {len(chunks)} chunks from {args.source_dir}")
    for s in sources:
        print(f"  {s}: {sum(1 for c in chunks if c['source'] == s)} chunk(s)")
    if args.dry_run:
        return

    index_name = args.index_name or default_index_name()
    if args.create_index:
        model = get_settings().embeddings
        if model not in EMBEDDING_DIMENSIONS:
            raise SystemExit(f"Unknown dimension for embedding model {model!r}; create the index manually")
        if PineconeVectorStore.ensure_index(index_name, EMBEDDING_DIMENSIONS[model]):
            print(f"Created index {index_name}")

    PineconeVectorStore(index_name=index_name).add_documents(chunks)
    print(f"Upserted {len(chunks)} chunks into {index_name}")


if __name__ == "__main__":
    main()
