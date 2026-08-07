"""Tests for span / passage-overlap metrics and span set loading."""

from __future__ import annotations

from agentic_rag.core.types import DocChunk
from agentic_rag.eval.span_eval import load_span_set
from agentic_rag.eval.span_metrics import (
    GoldSpan,
    LineRange,
    best_iou_for_chunk,
    intersection_lines,
    iou,
    score_span_retrieval,
)


def _chunk(
    source: str,
    start: int,
    end: int,
    *,
    text: str = "x",
) -> DocChunk:
    return DocChunk(
        source=source,
        text=text,
        line_start=start,
        line_end=end,
    )


def test_intersection_same_source() -> None:
    a = LineRange("a.md", 10, 20)
    b = LineRange("a.md", 15, 25)
    assert intersection_lines(a, b) == 6  # 15..20


def test_intersection_different_source() -> None:
    a = LineRange("a.md", 10, 20)
    b = LineRange("b.md", 10, 20)
    assert intersection_lines(a, b) == 0


def test_iou_partial_overlap() -> None:
    a = LineRange("a.md", 1, 10)  # 10 lines
    b = LineRange("a.md", 6, 15)  # 10 lines, inter=5 → IoU=5/15
    assert abs(iou(a, b) - (5 / 15)) < 1e-9


def test_iou_identical() -> None:
    a = LineRange("a.md", 5, 10)
    assert iou(a, a) == 1.0


def test_best_iou_picks_best_span() -> None:
    chunk = _chunk("features/scrape.md", 1200, 1220)
    spans = [
        GoldSpan(source="features/scrape.md", line_start=100, line_end=110),
        GoldSpan(source="features/scrape.md", line_start=1201, line_end=1275),
    ]
    assert best_iou_for_chunk(chunk, spans) > 0.0


def test_span_hit_and_wrong_section() -> None:
    gold = [
        GoldSpan(
            source="features/scrape.md",
            line_start=100,
            line_end=120,
            header="Target",
        )
    ]
    # Right file, wrong lines → wrong_section
    wrong = score_span_retrieval(
        [_chunk("features/scrape.md", 1, 20)],
        gold,
        ["features/scrape.md"],
        k=5,
    )
    assert wrong["file_hit"] is True
    assert wrong["span_hit"] is False
    assert wrong["wrong_section"] is True

    # Overlapping span → span_hit
    hit = score_span_retrieval(
        [_chunk("features/scrape.md", 110, 130)],
        gold,
        ["features/scrape.md"],
        k=5,
    )
    assert hit["span_hit"] is True
    assert hit["wrong_section"] is False
    assert hit["first_span_rank"] == 1
    assert float(hit["span_reciprocal_rank"]) == 1.0


def test_span_hit_requires_iou_threshold() -> None:
    gold = [GoldSpan(source="a.md", line_start=1, line_end=100)]
    # Tiny overlap: chunk 99-110 vs gold 1-100 → inter=2, IoU small
    chunk = _chunk("a.md", 99, 110)
    loose = score_span_retrieval([chunk], gold, ["a.md"], k=1, iou_hit_threshold=0.0)
    strict = score_span_retrieval([chunk], gold, ["a.md"], k=1, iou_hit_threshold=0.5)
    assert loose["span_hit"] is True
    assert strict["span_hit"] is False


def test_span_set_loads_eighteen_cases() -> None:
    cases, threshold = load_span_set()
    assert len(cases) == 18
    assert threshold == 0.0
    assert all(c.expected_spans for c in cases)
    assert cases[0].id == "span_001"
