"""JSON-file VectorStore: the default local backing store.

Serializes the whole :class:`SearchIndex` (entries + BM25 tokens + embeddings)
to a single pretty-printed JSON file. Zero infrastructure — good enough for the
markdown corpus; swapped for an ANN backend via the VectorStore seam when the
corpus outgrows brute-force cosine.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from agentic_rag.vectorstore.base import SearchIndex, VectorStore


class JsonVectorStore(VectorStore):
    """Reads/writes a :class:`SearchIndex` as a single JSON file."""

    name: ClassVar[str] = "json"

    def __init__(self, path: Path) -> None:
        self.path = path

    def save(self, index: SearchIndex) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(index.model_dump_json(indent=2), encoding="utf-8")

    def load(self) -> SearchIndex:
        if not self.path.exists():
            raise FileNotFoundError(f"Index file '{self.path}' not found.")
        return SearchIndex.model_validate_json(self.path.read_text(encoding="utf-8"))
