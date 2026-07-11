"""The Embedder seam.

An Embedder turns text into dense vectors. It is used in two places: at index
build time (embed every chunk) and at query time (embed the incoming query).
Backends (Gemini today; Cohere, OpenAI, local models later) subclass
:class:`Embedder` and fix their model/credentials at construction. Callers only
see ``embed`` (batch) and ``embed_query`` (single).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar


class EmbeddingError(RuntimeError):
    """Raised when an embedding backend fails or returns malformed output."""


class Embedder(ABC):
    """Turns text into dense vectors."""

    name: ClassVar[str]

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts, preserving order. One vector per input."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query. Defaults to a one-element batch."""
        return self.embed([text])[0]
