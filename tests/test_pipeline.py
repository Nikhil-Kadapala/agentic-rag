"""Tests for the pipeline orchestration.

The pipeline is tested through the Retriever seam: a fake retriever adapter
stands in for grep/hybrid, so no docs corpus, index file, or LLM is needed.
"""

from unittest.mock import MagicMock

from agentic_rag.core.types import DocChunk, GenerationResult, RetrievalResult
from agentic_rag.pipeline import Pipeline


class FakeRetriever:
    """In-memory adapter of the Retriever seam."""

    def __init__(self, chunks: list[DocChunk]) -> None:
        self.chunks = chunks
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, query: str, *, top_k: int = 5) -> RetrievalResult:
        self.calls.append((query, top_k))
        return RetrievalResult(query=query, chunks=self.chunks[:top_k])


class FakeReranker:
    """Reverses retrieval order and trims to top_k — a visible reorder that
    also records how many candidates it was handed (to assert over-fetch)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int, int]] = []

    def rerank(
        self, query: str, retrieval: RetrievalResult, *, top_k: int = 5
    ) -> RetrievalResult:
        self.calls.append((query, len(retrieval.chunks), top_k))
        reordered = list(reversed(retrieval.chunks))[:top_k]
        return RetrievalResult(query=retrieval.query, chunks=reordered)


def _make_chunks(n: int = 3) -> list[DocChunk]:
    return [
        DocChunk(
            source=f"features/doc_{i}.md",
            line_start=1 + i * 10,
            line_end=10 + i * 10,
            text=f"content {i}",
            score=1.0 - i * 0.1,
        )
        for i in range(n)
    ]


def _make_mock_generator() -> MagicMock:
    mock = MagicMock()
    mock.generate.return_value = GenerationResult(
        answer="This is a mock answer about Firecrawl.",
        sources=_make_chunks(1),
    )
    return mock


class TestPipeline:
    def test_pipeline_runs_retrieve_then_generate(self) -> None:
        retriever = FakeRetriever(_make_chunks())
        mock_gen = _make_mock_generator()
        pipeline = Pipeline(retriever, mock_gen)

        result = pipeline.run("scrape a page")

        # Retriever was called through the seam with the pipeline's top_k
        assert retriever.calls == [("scrape a page", 5)]

        # Generator should have been called with retrieval results
        mock_gen.generate.assert_called_once()
        call_args = mock_gen.generate.call_args
        assert call_args[0][0] == "scrape a page"  # query
        assert isinstance(call_args[0][1], RetrievalResult)  # retrieval

        # Result should have the mock answer
        assert "mock answer" in result.answer
        assert result.metrics["chunks_retrieved"] == 3
        # In-memory fakes run in microseconds; rounded ms can be 0.0
        assert result.metrics["total_ms"] >= 0

    def test_pipeline_passes_top_k(self) -> None:
        retriever = FakeRetriever(_make_chunks(5))
        pipeline = Pipeline(retriever, _make_mock_generator())

        result = pipeline.run("crawl a website", top_k=2)

        assert retriever.calls == [("crawl a website", 2)]
        assert result.metrics["chunks_retrieved"] == 2

    def test_pipeline_metrics_tracked(self) -> None:
        pipeline = Pipeline(FakeRetriever(_make_chunks()), _make_mock_generator())

        result = pipeline.run("crawl a website")

        assert "retrieve_ms" in result.metrics
        assert "generate_ms" in result.metrics
        assert "total_ms" in result.metrics
        # In-memory fakes run in microseconds; rounded ms can be 0.0
        assert result.metrics["total_ms"] >= 0

    def test_pipeline_sources_populated(self) -> None:
        pipeline = Pipeline(FakeRetriever(_make_chunks()), _make_mock_generator())

        result = pipeline.run("search the web")

        assert len(result.sources) == 3
        for src in result.sources:
            assert "file" in src
            assert "lines" in src
            assert "score" in src

    def test_pipeline_reranks_with_overfetch(self) -> None:
        retriever = FakeRetriever(_make_chunks(10))
        reranker = FakeReranker()
        pipeline = Pipeline(retriever, _make_mock_generator(), reranker=reranker)

        result = pipeline.run("q", top_k=3, retrieve_k=8)

        # Over-fetched 8 candidates, reranker trimmed to 3.
        assert retriever.calls == [("q", 8)]
        assert reranker.calls == [("q", 8, 3)]
        assert result.metrics["chunks_fetched"] == 8
        assert result.metrics["chunks_retrieved"] == 3
        assert "rerank_ms" in result.metrics

        # FakeReranker reversed the 8 fetched (doc_0..doc_7) and kept the first 3.
        sources = [c.source for c in result.retrieval.chunks]
        assert sources == [
            "features/doc_7.md",
            "features/doc_6.md",
            "features/doc_5.md",
        ]

    def test_pipeline_without_reranker_ignores_retrieve_k(self) -> None:
        retriever = FakeRetriever(_make_chunks(10))
        pipeline = Pipeline(retriever, _make_mock_generator())  # reranker=None

        result = pipeline.run("q", top_k=3, retrieve_k=8)

        # No reranker: retrieve top_k directly, retrieve_k is ignored.
        assert retriever.calls == [("q", 3)]
        assert "rerank_ms" not in result.metrics
        assert "chunks_fetched" not in result.metrics
