"""The Chunker seam and its providers."""

from __future__ import annotations

from typing import Any

from agentic_rag.chunker.base import (
    DEFAULT_CHUNK_OVERLAP_RATIO,
    DEFAULT_MAX_CHUNK_TOKENS,
    Chunker,
    RawChunk,
    estimate_tokens,
    format_chunk_text,
)
from agentic_rag.chunker.markdown import MarkdownChunker, chunk_markdown

_CHUNKERS: dict[str, type[Chunker]] = {
    MarkdownChunker.name: MarkdownChunker,
}


def make_chunker(name: str, **cfg: Any) -> Chunker:
    """Construct a Chunker provider by name (e.g. ``"markdown"``)."""
    try:
        cls = _CHUNKERS[name]
    except KeyError as exc:
        raise KeyError(f"Unknown chunker: {name!r} (known: {sorted(_CHUNKERS)})") from exc
    return cls(**cfg)


__all__ = [
    "DEFAULT_CHUNK_OVERLAP_RATIO",
    "DEFAULT_MAX_CHUNK_TOKENS",
    "Chunker",
    "MarkdownChunker",
    "RawChunk",
    "chunk_markdown",
    "estimate_tokens",
    "format_chunk_text",
    "make_chunker",
]
