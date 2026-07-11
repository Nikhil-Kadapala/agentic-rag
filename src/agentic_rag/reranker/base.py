"""The Reranker seam.

A Reranker re-orders (and trims) retrieved chunks against the query, sitting
between search and generation. There is no scoring backend yet — that lands in
P3 (cross-encoder or LLM-as-reranker). :class:`IdentityReranker` is the P1
placeholder so the seam is real and the pipeline can wire an optional rerank
step that is a safe no-op until a real provider ships.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from agentic_rag.core.types import RetrievalResult


class Reranker(ABC):
    """Re-orders retrieved chunks for a query and returns the top ``top_k``."""

    name: ClassVar[str]

    @abstractmethod
    def rerank(
        self, query: str, retrieval: RetrievalResult, *, top_k: int = 5
    ) -> RetrievalResult:
        ...


class IdentityReranker(Reranker):
    """No-op reranker: keeps retrieval order, trims to ``top_k``.

    The P1 default until a scoring reranker lands in P3.
    """

    name: ClassVar[str] = "identity"

    def rerank(
        self, query: str, retrieval: RetrievalResult, *, top_k: int = 5
    ) -> RetrievalResult:
        return RetrievalResult(query=retrieval.query, chunks=retrieval.chunks[:top_k])
