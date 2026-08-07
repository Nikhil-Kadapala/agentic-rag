"""Tests for graded relevance metrics and overlay loading."""

from __future__ import annotations

from unittest.mock import MagicMock

from agentic_rag.core.types import DocChunk, RetrievalResult
from agentic_rag.eval.eval_harness import (
    EvalTestCase,
    GradedSource,
    apply_graded_overlay,
    load_graded_overlay,
    run_eval_for_mode,
)
from agentic_rag.eval.graded_metrics import (
    answerable_at_k,
    average_precision_labeled,
    ndcg_at_k,
    score_ranking,
    unique_preserving_order,
)


def test_unique_preserving_order() -> None:
    assert unique_preserving_order(["a", "a", "b", "a", "c"]) == ["a", "b", "c"]


def test_answerable_at_k() -> None:
    assert answerable_at_k([0, 0, 2, 0, 0], k=5, threshold=2) is True
    assert answerable_at_k([0, 1, 1, 0, 0], k=5, threshold=2) is False
    assert answerable_at_k([3], k=5, threshold=2) is True


def test_ndcg_perfect_and_zero() -> None:
    grade_map = {"a": 3, "b": 2, "c": 1}
    perfect = ndcg_at_k([3, 2, 1], grade_map, k=3)
    assert abs(perfect - 1.0) < 1e-9
    zero = ndcg_at_k([0, 0, 0], grade_map, k=3)
    assert zero == 0.0


def test_ndcg_prefers_higher_grades_earlier() -> None:
    grade_map = {"a": 3, "b": 2}
    better = ndcg_at_k([3, 2], grade_map, k=2)
    worse = ndcg_at_k([2, 3], grade_map, k=2)
    assert better > worse


def test_map_labeled() -> None:
    grade_map = {"a": 3, "b": 2, "c": 0}
    # Relevant a,b found at ranks 1 and 3 → AP = (1/1 + 2/3) / 2
    ap = average_precision_labeled([3, 0, 2], grade_map, k=5, relevant_threshold=2)
    assert abs(ap - ((1.0 + 2.0 / 3.0) / 2.0)) < 1e-9


def test_score_ranking_scrape_case() -> None:
    grade_map = {
        "features/scrape.md": 3,
        "quickstarts/django.md": 2,
        "quickstarts/flask.md": 2,
    }
    # Old harness miss: framework quickstarts only
    scored = score_ranking(
        ["quickstarts/django.md", "quickstarts/flask.md", "quickstarts/fastapi.md"],
        grade_map,
        k=5,
        answerable_threshold=2,
    )
    assert scored["answerable_at_k"] is True
    assert scored["grades_at_k"][:2] == [2, 2]
    assert float(scored["ndcg_at_k"]) > 0.0


def test_graded_overlay_loads_anchor_queries() -> None:
    overlay = load_graded_overlay()
    assert "how to scrape a webpage" in overlay
    assert "what is lockdown mode" in overlay
    scrape = overlay["how to scrape a webpage"]
    sources = {g["source"]: g["grade"] for g in scrape["graded_sources"]}
    assert sources["features/scrape.md"] == 3
    assert sources["quickstarts/django.md"] == 2


def test_apply_graded_overlay_merges() -> None:
    cases = [
        EvalTestCase(
            query="how to scrape a webpage",
            expected_sources=["features/scrape.md"],
            category="Feature",
        )
    ]
    merged = apply_graded_overlay(cases)
    assert merged[0].has_grades
    assert merged[0].intent == "answerable_howto"
    assert any(g.source == "quickstarts/django.md" for g in merged[0].graded_sources)


def test_run_eval_emits_graded_aggregates() -> None:
    case = EvalTestCase(
        query="how to scrape a webpage",
        expected_sources=["features/scrape.md"],
        category="Feature",
        intent="answerable_howto",
        graded_sources=[
            GradedSource(source="features/scrape.md", grade=3),
            GradedSource(source="quickstarts/django.md", grade=2),
        ],
        answerable_threshold=2,
    )
    mock = MagicMock()
    mock.retrieve.return_value = RetrievalResult(
        query=case.query,
        chunks=[
            DocChunk(source="quickstarts/django.md", line_start=1, line_end=2, text="x"),
            DocChunk(source="features/scrape.md", line_start=1, line_end=2, text="y"),
        ],
    )
    report = run_eval_for_mode(mock, mode="dense", dataset=[case])
    assert report.hit_rate_at_1 == 0.0  # django first — binary miss
    assert report.graded_query_count == 1
    assert report.answerable_at_5 == 1.0  # django grade 2 counts
    assert report.ndcg_at_5 is not None and report.ndcg_at_5 > 0.0
    assert report.queries[0].answerable_at_5 is True
    assert report.queries[0].grades_at_k == [2, 3]
