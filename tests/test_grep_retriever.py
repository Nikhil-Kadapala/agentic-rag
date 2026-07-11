"""Tests for the grep-based retriever."""

from pathlib import Path

import pytest

from agentic_rag.retriever.grep_retriever import (
    GrepRetriever,
    _merge_ranges,
    tokenize_query,
)


# ---------------------------------------------------------------------------
# tokenize_query
# ---------------------------------------------------------------------------


class TestTokenizeQuery:
    def test_basic_query(self) -> None:
        tokens = tokenize_query("How do I scrape a page?")
        assert "scrape" in tokens
        assert "page" in tokens
        # Stopwords should be removed
        assert "how" not in tokens
        assert "do" not in tokens
        assert "i" not in tokens
        assert "a" not in tokens

    def test_preserves_technical_terms(self) -> None:
        tokens = tokenize_query("What is the /map endpoint?")
        # /map is preserved as a path-like token
        assert "/map" in tokens
        assert "endpoint" in tokens

    def test_empty_query(self) -> None:
        assert tokenize_query("") == []

    def test_only_stopwords(self) -> None:
        assert tokenize_query("how do I the a") == []

    def test_lowercases(self) -> None:
        tokens = tokenize_query("Firecrawl SCRAPE")
        assert "firecrawl" in tokens
        assert "scrape" in tokens

    def test_hyphenated_terms(self) -> None:
        tokens = tokenize_query("anti-bot protection")
        assert "anti-bot" in tokens
        assert "protection" in tokens


# ---------------------------------------------------------------------------
# _merge_ranges
# ---------------------------------------------------------------------------


class TestMergeRanges:
    def test_single_line(self) -> None:
        assert _merge_ranges([10], context=5, max_line=100) == [(5, 15)]

    def test_overlapping(self) -> None:
        # Lines 10 and 12 with context=5 → ranges (5,15) and (7,17) merge
        assert _merge_ranges([10, 12], context=5, max_line=100) == [(5, 17)]

    def test_non_overlapping(self) -> None:
        # Lines 10 and 30 with context=2 → (8,12) and (28,32), no overlap
        assert _merge_ranges([10, 30], context=2, max_line=100) == [(8, 12), (28, 32)]

    def test_clamps_to_bounds(self) -> None:
        assert _merge_ranges([2], context=5, max_line=10) == [(1, 7)]
        assert _merge_ranges([9], context=5, max_line=10) == [(4, 10)]

    def test_empty(self) -> None:
        assert _merge_ranges([], context=5, max_line=100) == []


# ---------------------------------------------------------------------------
# GrepRetriever (integration — runs against actual docs)
# ---------------------------------------------------------------------------

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs" / "firecrawl"


@pytest.mark.skipif(not DOCS_DIR.is_dir(), reason="docs/firecrawl not found")
class TestGrepRetrieverIntegration:
    def setup_method(self) -> None:
        self.retriever = GrepRetriever(DOCS_DIR)

    def test_scrape_query_returns_results(self) -> None:
        result = self.retriever.retrieve("scrape a page", top_k=3)
        assert len(result.chunks) > 0
        # The scrape feature doc should be highly ranked
        sources = [c.source for c in result.chunks]
        assert any("scrape" in s for s in sources)

    def test_map_endpoint_query(self) -> None:
        result = self.retriever.retrieve("map endpoint", top_k=3)
        assert len(result.chunks) > 0
        sources = [c.source for c in result.chunks]
        assert any("map" in s for s in sources)

    def test_empty_query_returns_empty(self) -> None:
        result = self.retriever.retrieve("")
        assert result.chunks == []

    def test_top_k_limits_files(self) -> None:
        retriever = GrepRetriever(DOCS_DIR, max_chunks_per_file=1)
        result = retriever.retrieve("firecrawl", top_k=2)
        # Should have at most 2 chunks (1 per file, 2 files)
        assert len(result.chunks) <= 2

    def test_chunks_have_valid_fields(self) -> None:
        retriever = GrepRetriever(DOCS_DIR, max_chunks_per_file=1)
        result = retriever.retrieve("scrape", top_k=1)
        if result.chunks:
            chunk = result.chunks[0]
            assert chunk.source
            assert chunk.line_start >= 1
            assert chunk.line_end >= chunk.line_start
            assert chunk.text
            assert 0.0 <= chunk.score <= 1.0
