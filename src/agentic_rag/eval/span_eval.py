"""Section-sensitive (span) retrieval evaluation harness."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from agentic_rag.eval.span_metrics import GoldSpan, score_span_retrieval
from agentic_rag.reranker.base import Reranker
from agentic_rag.retriever.base import Retriever

SPAN_SET_PATH = Path(__file__).with_name("span_sensitive_set.json")


class SpanTestCase(BaseModel):
    id: str
    query: str
    expected_sources: list[str] = Field(default_factory=list)
    expected_spans: list[GoldSpan] = Field(default_factory=list)
    category: str = "section_sensitive"
    doc_type: str = "prose"


def load_span_set(path: Path = SPAN_SET_PATH) -> tuple[list[SpanTestCase], float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = [SpanTestCase.model_validate(c) for c in payload["cases"]]
    iou_threshold = float(payload.get("iou_hit_threshold", 0.0))
    return cases, iou_threshold


@dataclass
class SpanQueryResult:
    case_id: str
    query: str
    expected_sources: list[str]
    expected_spans: list[dict[str, object]]
    retrieved: list[dict[str, object]]
    file_hit: bool
    span_hit: bool
    wrong_section: bool
    best_iou: float
    first_span_rank: int | None
    span_reciprocal_rank: float
    mean_chunk_lines: float


@dataclass
class SpanEvalReport:
    mode: str
    n_queries: int
    file_hit_rate: float
    span_hit_rate: float
    wrong_section_rate: float
    mean_best_iou: float
    span_mrr: float
    mean_chunk_lines: float
    queries: list[SpanQueryResult] = field(default_factory=list)


def run_span_eval_for_mode(
    retriever: Retriever,
    mode: str,
    *,
    top_k: int = 5,
    reranker: Reranker | None = None,
    retrieve_k: int | None = None,
    dataset: list[SpanTestCase] | None = None,
    iou_hit_threshold: float = 0.0,
) -> SpanEvalReport:
    if dataset is None:
        dataset, iou_hit_threshold = load_span_set()

    results: list[SpanQueryResult] = []
    for case in dataset:
        fetch_k = retrieve_k if (reranker is not None and retrieve_k) else top_k
        retrieval = retriever.retrieve(case.query, top_k=fetch_k)
        if reranker is not None:
            retrieval = reranker.rerank(case.query, retrieval, top_k=top_k)
        chunks = retrieval.chunks[:top_k]
        scored = score_span_retrieval(
            chunks,
            case.expected_spans,
            case.expected_sources,
            k=top_k,
            iou_hit_threshold=iou_hit_threshold,
        )
        results.append(
            SpanQueryResult(
                case_id=case.id,
                query=case.query,
                expected_sources=list(case.expected_sources),
                expected_spans=[s.model_dump() for s in case.expected_spans],
                retrieved=[
                    {
                        "source": c.source,
                        "line_start": c.line_start,
                        "line_end": c.line_end,
                        "score": c.score,
                        "best_iou": best_iou_safe(c, case.expected_spans),
                    }
                    for c in chunks
                ],
                file_hit=bool(scored["file_hit"]),
                span_hit=bool(scored["span_hit"]),
                wrong_section=bool(scored["wrong_section"]),
                best_iou=float(scored["best_iou"]),
                first_span_rank=scored["first_span_rank"]
                if isinstance(scored["first_span_rank"], int)
                else None,
                span_reciprocal_rank=float(scored["span_reciprocal_rank"]),
                mean_chunk_lines=float(scored["mean_chunk_lines"]),
            )
        )

    n = len(results) or 1
    return SpanEvalReport(
        mode=mode,
        n_queries=len(results),
        file_hit_rate=sum(1 for r in results if r.file_hit) / n,
        span_hit_rate=sum(1 for r in results if r.span_hit) / n,
        wrong_section_rate=sum(1 for r in results if r.wrong_section) / n,
        mean_best_iou=sum(r.best_iou for r in results) / n,
        span_mrr=sum(r.span_reciprocal_rank for r in results) / n,
        mean_chunk_lines=sum(r.mean_chunk_lines for r in results) / n,
        queries=results,
    )


def best_iou_safe(chunk: object, spans: list[GoldSpan]) -> float:
    from agentic_rag.eval.span_metrics import best_iou_for_chunk
    from agentic_rag.core.types import DocChunk

    assert isinstance(chunk, DocChunk)
    return best_iou_for_chunk(chunk, spans)


def span_report_to_dict(report: SpanEvalReport) -> dict[str, object]:
    return asdict(report)
