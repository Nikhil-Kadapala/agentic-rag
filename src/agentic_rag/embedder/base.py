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
    """Turns text into dense vectors.

    Providers carry their identity on the seam: ``name`` is the provider slug
    (a class constant, e.g. ``"gemini"``) and ``model`` is the specific model
    the instance was constructed with (e.g. ``"gemini-embedding-001"``). The
    retriever reads both to validate that the query embedder matches the one
    that built the index — an index and a query embedded by different models
    live in different vector spaces, so their cosine similarity is meaningless.
    Every provider MUST set ``self.model`` in ``__init__``.
    """

    name: ClassVar[str]
    model: str

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts, preserving order. One vector per input."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query. Defaults to a one-element batch."""
        return self.embed([text])[0]
