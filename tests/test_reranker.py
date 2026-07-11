"""Tests for the Reranker seam and its providers."""

import pytest

from agentic_rag.core.types import DocChunk, RetrievalResult
from agentic_rag.reranker import IdentityReranker, Reranker, make_reranker
from agentic_rag.reranker.flashrank import FlashRankReranker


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


class _FakeRanker:
    """Stands in for flashrank.Ranker — returns canned reranked passages so the
    tests never download a model or hit onnxruntime."""

    def __init__(self, ranked: list[tuple[int, float]]) -> None:
        self._ranked = ranked  # (chunk index, score), already in ranked order

    def rerank(self, request: object) -> list[dict[str, object]]:
        return [{"id": i, "score": s, "text": ""} for i, s in self._ranked]


def test_flashrank_reorders_and_stamps_scores() -> None:
    # Retrieval order is 0,1,2; the reranker promotes chunk 2 to the top.
    fake = _FakeRanker([(2, 0.95), (0, 0.40), (1, 0.10)])
    out = FlashRankReranker(ranker=fake).rerank("q", _retrieval(3), top_k=2)

    assert [c.source for c in out.chunks] == ["2.md", "0.md"]
    # The cross-encoder score replaces the retrieval score.
    assert out.chunks[0].score == pytest.approx(0.95)
    assert out.chunks[1].score == pytest.approx(0.40)


def test_flashrank_empty_retrieval_short_circuits() -> None:
    out = FlashRankReranker(ranker=_FakeRanker([])).rerank(
        "q", RetrievalResult(query="q", chunks=[]), top_k=5
    )
    assert out.chunks == []


def test_make_reranker_returns_flashrank_without_loading_model() -> None:
    r = make_reranker("flashrank")
    assert isinstance(r, FlashRankReranker)
    assert r.name == "flashrank"
    # Model construction (and its download) is deferred, not done at build time.
    assert r._ranker is None
