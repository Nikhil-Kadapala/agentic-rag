"""The Retriever seam.

Anything that turns a query into a ranked RetrievalResult subclasses this
base. Callers (pipeline, eval harness) depend on it alone; adapter-specific
knobs — retrieval mode, fusion parameters, grep context lines — are fixed when
the adapter is constructed, not passed per call.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from agentic_rag.core.types import RetrievalResult


class Retriever(ABC):
    name: ClassVar[str]

    @abstractmethod
    def retrieve(self, query: str, *, top_k: int = 5) -> RetrievalResult:
        """Return the top_k best-matching chunks for the query."""
        ...
