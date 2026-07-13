"""Unit tests for the retrieval evaluation harness."""

from unittest.mock import MagicMock

from agentic_rag.core.types import DocChunk, RetrievalResult
from agentic_rag.eval.eval_harness import (
    EvalReport,
    EvalTestCase,
    QueryResult,
    generate_comparison_markdown,
    run_eval_for_mode,
)

# Fixed 12-case fixture so metric assertions stay pinned regardless of how large
# the real golden set (golden_set.json) grows.
_FIXTURE_DATASET = [
    EvalTestCase(
        query="how to scrape a webpage", expected_sources=["features/scrape.md"], category="Feature"
    ),
    EvalTestCase(
        query="what is the crawl endpoint",
        expected_sources=["api-reference/endpoint/crawl-post.md"],
        category="API",
    ),
    *[
        EvalTestCase(query=f"filler query {i}", expected_sources=[f"none/{i}.md"], category="Filler")
        for i in range(10)
    ],
]


def test_mrr_and_hit_rate_calculations() -> None:
    # Set up mock retriever
    mock_retriever = MagicMock()

    # We want retrieve to return specific results per query
    # Our test queries:
    # 1. "how to scrape a webpage" -> expected: "features/scrape.md"
    # Let's say it retrieves "features/scrape.md" at rank 2
    # 2. "what is the crawl endpoint" -> expected: "api-reference/endpoint/crawl-post.md"
    # Let's say it retrieves "api-reference/endpoint/crawl-post.md" at rank 1
    # 3. All other queries retrieve nothing relevant (rank = None, RR = 0)

    def side_effect(query, *, top_k):
        if "scrape" in query:
            return RetrievalResult(
                query=query,
                chunks=[
                    DocChunk(source="dummy.md", line_start=1, line_end=2, text="foo"),
                    DocChunk(source="features/scrape.md", line_start=1, line_end=2, text="bar"),
                ],
            )
        elif "crawl" in query:
            return RetrievalResult(
                query=query,
                chunks=[
                    DocChunk(source="api-reference/endpoint/crawl-post.md", line_start=1, line_end=2, text="baz"),
                ],
            )
        else:
            return RetrievalResult(query=query, chunks=[])
            
    mock_retriever.retrieve.side_effect = side_effect

    # Run eval against the fixed 12-case fixture (decoupled from golden_set.json size).
    report = run_eval_for_mode(mock_retriever, mode="bm25", top_k=5, dataset=_FIXTURE_DATASET)
    
    # Total queries is 12 (from EVAL_DATASET)
    # Match counts:
    # - "how to scrape a webpage": first_match_rank = 2, RR = 0.5. Hit@1=False, Hit@3=True, Hit@5=True
    # - "what is the crawl endpoint": first_match_rank = 1, RR = 1.0. Hit@1=True, Hit@3=True, Hit@5=True
    # - Others: rank = None, RR = 0.0. Hit@1,3,5 = False
    # Hits:
    # - Hit@1: 1 / 12 = ~0.0833
    # - Hit@3: 2 / 12 = ~0.1667
    # - Hit@5: 2 / 12 = ~0.1667
    # - MRR: (0.5 + 1.0 + 0*10) / 12 = 1.5 / 12 = 0.125
    
    assert abs(report.hit_rate_at_1 - (1.0 / 12.0)) < 1e-4
    assert abs(report.hit_rate_at_3 - (2.0 / 12.0)) < 1e-4
    assert abs(report.hit_rate_at_5 - (2.0 / 12.0)) < 1e-4
    assert report.mrr_at_5 == 0.125
    
    assert len(report.queries) == 12


def test_eval_over_fetches_and_reranks() -> None:
    # Retriever surfaces the expected doc at rank 2 (behind a distractor).
    def side_effect(query: str, *, top_k: int) -> RetrievalResult:
        if "scrape" in query:
            return RetrievalResult(
                query=query,
                chunks=[
                    DocChunk(source="dummy.md", line_start=1, line_end=2, text="foo"),
                    DocChunk(source="features/scrape.md", line_start=1, line_end=2, text="bar"),
                ],
            )
        return RetrievalResult(query=query, chunks=[])

    mock_retriever = MagicMock()
    mock_retriever.retrieve.side_effect = side_effect

    class _PromoteScrapeReranker:
        """Moves any features/scrape.md chunk to the front."""

        name = "fake"

        def rerank(
            self, query: str, retrieval: RetrievalResult, *, top_k: int = 5
        ) -> RetrievalResult:
            ordered = sorted(
                retrieval.chunks, key=lambda c: c.source != "features/scrape.md"
            )
            return RetrievalResult(query=retrieval.query, chunks=ordered[:top_k])

    report = run_eval_for_mode(
        mock_retriever,
        mode="bm25+rerank",
        top_k=5,
        reranker=_PromoteScrapeReranker(),
        retrieve_k=10,
        dataset=_FIXTURE_DATASET,
    )

    # Every retrieval over-fetched retrieve_k, not top_k.
    assert all(
        call.kwargs["top_k"] == 10 for call in mock_retriever.retrieve.call_args_list
    )
    # The reranker promoted scrape.md from rank 2 to rank 1.
    scrape_q = next(q for q in report.queries if "scrape" in q.query)
    assert scrape_q.first_match_rank == 1
    assert scrape_q.hit_at_1 is True


def test_comparison_markdown_generation() -> None:
    # Minimal report mocks
    q_result = QueryResult(
        query="test query",
        category="Test",
        expected=["test.md"],
        retrieved=["dummy.md", "test.md"],
        first_match_rank=2,
        reciprocal_rank=0.5,
        hit_at_1=False,
        hit_at_3=True,
        hit_at_5=True,
    )
    
    report_bm25 = EvalReport(
        mode="bm25",
        hit_rate_at_1=0.5,
        hit_rate_at_3=0.8,
        hit_rate_at_5=0.9,
        mrr_at_5=0.65,
        queries=[q_result] * 12,  # Must match size of EVAL_DATASET
    )
    report_hybrid = EvalReport(
        mode="hybrid",
        hit_rate_at_1=0.7,
        hit_rate_at_3=0.9,
        hit_rate_at_5=0.95,
        mrr_at_5=0.82,
        queries=[q_result] * 12,
    )
    
    md = generate_comparison_markdown([report_bm25, report_hybrid])
    
    assert "# Retrieval Performance Comparison Report" in md
    assert "BM25" in md
    assert "HYBRID" in md
    assert "test query" in md
    # Table headers
    assert "BM25 Rank" in md
    assert "HYBRID Rank" in md
