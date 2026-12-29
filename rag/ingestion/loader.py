"""
Loader for knowledge-base documents (Markdown/text, PDF, CSV, JSON).

Every loader returns documents in the shape the chunker expects:
    {"text": str, "source": <file name>, "metadata": dict}
"""
import csv
import json
import logging
import os
from typing import Any, Dict, List

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

logger = logging.getLogger(__name__)

TEXT_EXTENSIONS = (".md", ".markdown", ".txt")


class DocumentLoader:
    def __init__(self, source_dir: str):
        if not os.path.isdir(source_dir):
            raise FileNotFoundError(f"Knowledge-base directory not found: {source_dir}")
        self.source_dir = source_dir

    def _files(self, extensions) -> List[str]:
        return sorted(f for f in os.listdir(self.source_dir) if f.lower().endswith(extensions))

    @staticmethod
    def _doc(text: str, source: str, **metadata: Any) -> Dict[str, Any]:
        return {"text": text, "source": source, "metadata": {"source": source, **metadata}}

    def load_text(self) -> List[Dict[str, Any]]:
        """Markdown and plain-text files, one document per file."""
        docs = []
        for fname in self._files(TEXT_EXTENSIONS):
            with open(os.path.join(self.source_dir, fname), "r", encoding="utf-8") as f:
                text = f.read().strip()
            if text:
                docs.append(self._doc(text, fname))
        return docs

    def load_json(self) -> List[Dict[str, Any]]:
        """JSON files: an object with a "text" field, or a list of such objects."""
        docs = []
        for fname in self._files((".json",)):
            fpath = os.path.join(self.source_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, json.JSONDecodeError) as e:
                logger.error("Error loading %s: %s", fpath, e)
                continue
            for item in data if isinstance(data, list) else [data]:
                if isinstance(item, dict) and item.get("text"):
                    extra = {k: v for k, v in item.items() if k != "text" and isinstance(v, (str, int, float, bool))}
                    docs.append(self._doc(item["text"], fname, **extra))
                else:
                    docs.append(self._doc(json.dumps(item, ensure_ascii=False), fname))
        return docs

    def load_pdf(self) -> List[Dict[str, Any]]:
        """PDF files, one document per file (needs the optional pypdf package)."""
        files = self._files((".pdf",))
        if files and PdfReader is None:
            logger.warning("pypdf not installed: skipping %d PDF file(s)", len(files))
            return []
        docs = []
        for fname in files:
            fpath = os.path.join(self.source_dir, fname)
            try:
                reader = PdfReader(fpath)
                text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
            except Exception as e:  # pypdf raises a variety of errors on malformed files
                logger.error("Error loading %s: %s", fpath, e)
                continue
            if text:
                docs.append(self._doc(text, fname))
        return docs

    def load_csv(self) -> List[Dict[str, Any]]:
        """CSV files, one document per row rendered as "column: value" lines."""
        docs = []
        for fname in self._files((".csv",)):
            fpath = os.path.join(self.source_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8", newline="") as f:
                    for i, row in enumerate(csv.DictReader(f)):
                        text = "\n".join(f"{k}: {v}" for k, v in row.items() if v)
                        if text:
                            docs.append(self._doc(text, fname, row=i))
            except (OSError, csv.Error) as e:
                logger.error("Error loading %s: %s", fpath, e)
        return docs

    def load_all(self) -> List[Dict[str, Any]]:
        return self.load_text() + self.load_json() + self.load_pdf() + self.load_csv()
