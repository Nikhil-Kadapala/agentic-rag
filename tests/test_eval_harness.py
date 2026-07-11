"""Unit tests for the retrieval evaluation harness."""

from unittest.mock import MagicMock

from agentic_rag.core.types import DocChunk, RetrievalResult
from agentic_rag.eval.eval_harness import (
    EvalReport,
    QueryResult,
    generate_comparison_markdown,
    run_eval_for_mode,
)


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

    # Run eval
    report = run_eval_for_mode(mock_retriever, mode="bm25", top_k=5)
    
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
