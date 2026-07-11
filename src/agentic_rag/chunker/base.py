"""The Chunker seam.

A Chunker splits one document's text into :class:`RawChunk` pieces sized for
the embedding model. Splitting strategy and budgets are fixed at construction;
callers (the indexer) only see ``chunk(content, source)``. Markdown is the
only provider today; a non-markdown fallback is the documented P5 extension.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

# Default guardrails. gemini-embedding-001 truncates input beyond ~2048 tokens,
# so we split well below that to leave headroom for the "Section: ..." breadcrumb
# that format_chunk_text prepends before embedding.
DEFAULT_MAX_CHUNK_TOKENS = 1800
DEFAULT_CHUNK_OVERLAP_RATIO = 0.15


@dataclass
class RawChunk:
    source: str
    headers: list[str]  # e.g., ["Scrape", "Installation"]
    lines: list[str]
    line_start: int
    line_end: int


def estimate_tokens(text: str) -> int:
    """Rough upper-bound token estimate for the embedding model.

    gemini-embedding-001 uses a SentencePiece tokenizer that we do not bundle
    offline, so we approximate. We deliberately over-count (max of a word-based
    and a char-based estimate) so oversized sections split *before* they reach
    the model's ~2048-token ceiling and get silently truncated.
    """
    words = len(text.split())
    chars = len(text)
    return max(int(words * 1.3) + 1, chars // 4 + 1)


def format_chunk_text(chunk: RawChunk) -> str:
    """Format chunk text to include source header context for better retrieval/generation."""
    prefix = ""
    if chunk.headers:
        hierarchy = " > ".join(h for h in chunk.headers if h)
        if hierarchy:
            prefix = f"Section: {hierarchy}\n"

    body = "\n".join(chunk.lines)
    return f"{prefix}{body}"


class Chunker(ABC):
    """Splits a document into embeddable chunks."""

    name: ClassVar[str]

    @abstractmethod
    def chunk(self, content: str, source: str) -> list[RawChunk]:
        """Split ``content`` (one document) into chunks attributed to ``source``."""
        ...
