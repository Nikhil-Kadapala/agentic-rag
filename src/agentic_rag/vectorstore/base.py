"""The VectorStore seam.

A VectorStore persists and reloads a :class:`SearchIndex` — the pre-computed
chunk metadata, BM25 tokens, and dense embeddings that retrieval reads from.
Backends (a local JSON file today; Weaviate, pgvector, ZeroEntropy later)
subclass :class:`VectorStore` and fix their location/connection at
construction. Callers only see ``save`` and ``load``.

Approximate-nearest-neighbour search is intentionally *not* on this seam yet:
the hybrid retriever needs a full ranking over every entry to fuse with BM25,
which the current brute-force cosine path provides. A ``search`` method is the
natural extension when an ANN backend lands (see P5).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel

MANIFEST_FILENAME = "manifest.json"


def tokenize(text: str) -> list[str]:
    """Tokenize text for BM25 matching.

    Lives with the persisted schema because the ``tokens`` field of
    :class:`IndexEntry` and query-time tokenization MUST agree — the indexer
    and the retriever both import this one function.
    """
    # Simple whitespace/word boundaries, lowercased
    words = text.lower().split()
    # Strip basic punctuation
    cleaned = []
    for w in words:
        w_clean = "".join(c for c in w if c.isalnum() or c in "-_./")
        if len(w_clean) > 1:
            cleaned.append(w_clean)
    return cleaned


class IndexEntry(BaseModel):
    id: str
    source: str
    headers: list[str]
    text: str
    line_start: int
    line_end: int
    tokens: list[str]  # pre-tokenized words for BM25 speeds
    token_estimate: int = 0  # approx embedding-model tokens for the formatted text


class SearchIndex(BaseModel):
    entries: list[IndexEntry]
    embeddings: list[list[float]]


class IndexManifest(BaseModel):
    """Build provenance for a persisted index, stored as ``manifest.json``
    next to the index artifact.

    The path only says *where* an index lives (``indexes/<corpus>/<store>/``);
    the manifest says *what* it is — which chunker/embedder built it and with
    which knobs — so the retriever can validate its query-time config at load
    instead of silently fusing mismatched vector spaces.
    """

    version: int = 1
    corpus: str  # docs dir the index was built from
    store: str  # VectorStore provider name, e.g. "json"
    chunker: str  # Chunker provider name, e.g. "markdown"
    max_chunk_tokens: int
    chunk_overlap_ratio: float
    embedder: str | None = None  # Embedder provider name; None = dummy zero vectors
    embedding_model: str | None = None
    embedding_dims: int = 0
    files: int
    chunks: int
    built_at: str  # ISO 8601, UTC


def manifest_path_for(index_path: Path) -> Path:
    """The manifest sits next to the index artifact."""
    return index_path.parent / MANIFEST_FILENAME


def save_manifest(manifest: IndexManifest, index_path: Path) -> Path:
    path = manifest_path_for(index_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_manifest(index_path: Path) -> IndexManifest | None:
    """Load the manifest for an index, or None for legacy manifest-less indexes."""
    path = manifest_path_for(index_path)
    if not path.exists():
        return None
    return IndexManifest.model_validate_json(path.read_text(encoding="utf-8"))


class VectorStore(ABC):
    """Persistence backend for a :class:`SearchIndex`.

    Concrete stores fix their location/connection at construction time.
    """

    name: ClassVar[str]

    @abstractmethod
    def save(self, index: SearchIndex) -> None:
        """Persist the index to this store's backing location."""
        ...

    @abstractmethod
    def load(self) -> SearchIndex:
        """Load the index from this store's backing location."""
        ...
