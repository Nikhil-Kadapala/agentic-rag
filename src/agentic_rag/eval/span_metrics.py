"""Passage / span-overlap metrics for section-sensitive retrieval eval."""

from __future__ import annotations

from dataclasses import dataclass

from agentic_rag.core.types import DocChunk
from pydantic import BaseModel, Field


class GoldSpan(BaseModel):
    source: str
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    header: str = ""


@dataclass(frozen=True)
class LineRange:
    source: str
    line_start: int
    line_end: int

    @property
    def length(self) -> int:
        return max(0, self.line_end - self.line_start + 1)


def intersection_lines(a: LineRange, b: LineRange) -> int:
    if a.source != b.source:
        return 0
    start = max(a.line_start, b.line_start)
    end = min(a.line_end, b.line_end)
    return max(0, end - start + 1)


def iou(a: LineRange, b: LineRange) -> float:
    inter = intersection_lines(a, b)
    if inter == 0:
        return 0.0
    union = a.length + b.length - inter
    return inter / union if union else 0.0


def chunk_to_range(chunk: DocChunk) -> LineRange:
    return LineRange(chunk.source, chunk.line_start, chunk.line_end)


def best_iou_for_chunk(chunk: DocChunk, gold_spans: list[GoldSpan]) -> float:
    cr = chunk_to_range(chunk)
    best = 0.0
    for span in gold_spans:
        best = max(
            best,
            iou(cr, LineRange(span.source, span.line_start, span.line_end)),
        )
    return best


def best_intersection_for_chunk(chunk: DocChunk, gold_spans: list[GoldSpan]) -> int:
    cr = chunk_to_range(chunk)
    best = 0
    for span in gold_spans:
        best = max(
            best,
            intersection_lines(cr, LineRange(span.source, span.line_start, span.line_end)),
        )
    return best


def score_span_retrieval(
    chunks: list[DocChunk],
    gold_spans: list[GoldSpan],
    expected_sources: list[str],
    *,
    k: int = 5,
    iou_hit_threshold: float = 0.0,
) -> dict[str, float | bool | int | None]:
    """Score top-k chunks against gold line spans.

    - file_hit: any chunk from an expected source
    - span_hit: any chunk overlaps a gold span (IoU > threshold, or any
      intersection when threshold is 0)
    - wrong_section: file_hit and not span_hit
    - best_iou: max IoU among top-k chunks vs any gold span
    """
    top = chunks[:k]
    file_hit = any(c.source in expected_sources for c in top)

    best_iou = 0.0
    span_hit = False
    for chunk in top:
        chunk_iou = best_iou_for_chunk(chunk, gold_spans)
        best_iou = max(best_iou, chunk_iou)
        inter = best_intersection_for_chunk(chunk, gold_spans)
        if iou_hit_threshold <= 0:
            if inter > 0:
                span_hit = True
        elif chunk_iou > iou_hit_threshold:
            span_hit = True

    wrong_section = bool(file_hit and not span_hit)

    # Rank of first span hit (1-indexed), for MRR-style span metric
    first_span_rank: int | None = None
    for rank, chunk in enumerate(top, 1):
        inter = best_intersection_for_chunk(chunk, gold_spans)
        chunk_iou = best_iou_for_chunk(chunk, gold_spans)
        ok = inter > 0 if iou_hit_threshold <= 0 else chunk_iou > iou_hit_threshold
        if ok:
            first_span_rank = rank
            break

    span_rr = (1.0 / first_span_rank) if first_span_rank else 0.0

    return {
        "file_hit": file_hit,
        "span_hit": span_hit,
        "wrong_section": wrong_section,
        "best_iou": best_iou,
        "first_span_rank": first_span_rank,
        "span_reciprocal_rank": span_rr,
        "mean_chunk_lines": (
            sum(c.line_end - c.line_start + 1 for c in top) / len(top) if top else 0.0
        ),
    }
