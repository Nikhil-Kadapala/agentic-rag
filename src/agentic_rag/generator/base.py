"""The Generator seam.

A Generator turns a query plus retrieved context into a grounded answer.
Backends (Gemini today; other LLM providers later) subclass :class:`Generator`
and fix their model/credentials at construction. Callers only see ``generate``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from agentic_rag.core.types import GenerationResult, RetrievalResult


class Generator(ABC):
    """Produces a grounded answer from a query and retrieved chunks."""

    name: ClassVar[str]

    @abstractmethod
    def generate(self, query: str, retrieval: RetrievalResult) -> GenerationResult:
        ...
