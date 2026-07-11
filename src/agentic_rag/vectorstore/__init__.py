"""The VectorStore seam and its backends."""

from __future__ import annotations

from typing import Any

from agentic_rag.vectorstore.base import (
    MANIFEST_FILENAME,
    IndexEntry,
    IndexManifest,
    SearchIndex,
    VectorStore,
    load_manifest,
    manifest_path_for,
    save_manifest,
    tokenize,
)
from agentic_rag.vectorstore.json_store import JsonVectorStore

_VECTOR_STORES: dict[str, type[VectorStore]] = {
    JsonVectorStore.name: JsonVectorStore,
}


def make_vector_store(name: str, **cfg: Any) -> VectorStore:
    """Construct a VectorStore backend by name, e.g.
    ``make_vector_store("json", path=Path("index.json"))``. Backend-specific
    construction args (``path`` for JSON, connection config for a DB) go in
    ``cfg``."""
    try:
        cls = _VECTOR_STORES[name]
    except KeyError as exc:
        raise KeyError(
            f"Unknown vector store: {name!r} (known: {sorted(_VECTOR_STORES)})"
        ) from exc
    return cls(**cfg)


__all__ = [
    "MANIFEST_FILENAME",
    "IndexEntry",
    "IndexManifest",
    "JsonVectorStore",
    "SearchIndex",
    "VectorStore",
    "load_manifest",
    "make_vector_store",
    "manifest_path_for",
    "save_manifest",
    "tokenize",
]
