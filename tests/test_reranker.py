"""Tests for the Reranker seam and the identity stub."""

import pytest

from agentic_rag.core.types import DocChunk, RetrievalResult
from agentic_rag.reranker import IdentityReranker, Reranker, make_reranker


def _retrieval(n: int) -> RetrievalResult:
    return RetrievalResult(
        query="q",
        chunks=[
            DocChunk(source=f"{i}.md", line_start=1, line_end=2, text="t", score=1.0 - i * 0.1)
            for i in range(n)
        ],
    )


def test_identity_reranker_preserves_order_and_trims() -> None:
    out = IdentityReranker().rerank("q", _retrieval(5), top_k=2)
    assert [c.source for c in out.chunks] == ["0.md", "1.md"]


def test_identity_reranker_keeps_all_when_top_k_exceeds() -> None:
    out = IdentityReranker().rerank("q", _retrieval(3), top_k=10)
    assert len(out.chunks) == 3


def test_make_reranker_returns_identity() -> None:
    r = make_reranker("identity")
    assert isinstance(r, Reranker)
    assert r.name == "identity"


def test_make_reranker_unknown_raises() -> None:
    with pytest.raises(KeyError):
        make_reranker("cohere")
