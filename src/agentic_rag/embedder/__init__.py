"""The Embedder seam and its providers."""

from __future__ import annotations

from typing import Any

from agentic_rag.embedder.base import Embedder, EmbeddingError
from agentic_rag.embedder.gemini import GeminiEmbedder

_EMBEDDERS: dict[str, type[Embedder]] = {
    GeminiEmbedder.name: GeminiEmbedder,
}


def make_embedder(name: str, **cfg: Any) -> Embedder:
    """Construct an Embedder provider by name (e.g. ``"gemini"``)."""
    try:
        cls = _EMBEDDERS[name]
    except KeyError as exc:
        raise KeyError(f"Unknown embedder: {name!r} (known: {sorted(_EMBEDDERS)})") from exc
    return cls(**cfg)


__all__ = [
    "Embedder",
    "EmbeddingError",
    "GeminiEmbedder",
    "make_embedder",
]
