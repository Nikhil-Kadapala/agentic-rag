"""Retrieval Evaluation Harness.

Defines the evaluation dataset (ground-truth queries and expected target documents)
and computes Hit Rate@K / MRR@K (Track A: canonical file discovery) plus graded
nDCG@K / Answerable@K / MAP (Track B: multi-valid answerability).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from agentic_rag.eval.graded_metrics import score_ranking
from agentic_rag.reranker.base import Reranker
from agentic_rag.retriever.base import Retriever


class GradedSource(BaseModel):
    """A labeled source with a 0–3 relevance grade for a query."""

    source: str
    grade: int = Field(ge=0, le=3)
    note: str = ""


class EvalTestCase(BaseModel):
    """Ground truth query and its expected target documents.

    `expected_sources` drives Track A (canonical file Hit@k).
    `graded_sources` drives Track B (nDCG / Answerable). Unlisted retrieved
    files score as grade 0. `doc_type` ("prose" | "api-ref") marks whether the
    gold doc is answerable via prose or is YAML/OpenAPI-heavy. `origin`
    ("anchor" | "synthetic") tracks hand-curated vs LLM-generated cases.
    """

    query: str
    expected_sources: list[str] = Field(default_factory=list)
    category: str
    doc_type: str = "prose"
    origin: str = "anchor"
    verified: bool = True
    intent: str = "unknown"
    graded_sources: list[GradedSource] = Field(default_factory=list)
    answerable_threshold: int = 2

    def grade_map(self) -> dict[str, int]:
        return {g.source: g.grade for g in self.graded_sources}

    @property
    def has_grades(self) -> bool:
        return bool(self.graded_sources)


GOLDEN_SET_PATH = Path(__file__).with_name("golden_set.json")
GRADED_ANCHOR_PATH = Path(__file__).with_name("graded_anchor_12.json")


def load_golden_set(path: Path = GOLDEN_SET_PATH) -> list[EvalTestCase]:
    """Load the retrieval golden set from its JSON file."""
    payload = json.loads(path.read_text())
    return [EvalTestCase.model_validate(case) for case in payload["cases"]]


def load_graded_overlay(path: Path = GRADED_ANCHOR_PATH) -> dict[str, dict]:
    """Load query → graded overlay payload (intent, graded_sources, threshold)."""
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    default_threshold = int(payload.get("answerable_threshold", 2))
    out: dict[str, dict] = {}
    for case in payload.get("cases", []):
        out[case["query"]] = {
            "intent": case.get("intent", "unknown"),
            "graded_sources": case.get("graded_sources", []),
            "answerable_threshold": case.get("answerable_threshold", default_threshold),
        }
    return out


def apply_graded_overlay(
    cases: list[EvalTestCase],
    overlay: dict[str, dict] | None = None,
) -> list[EvalTestCase]:
    """Return copies of cases with graded overlay fields merged by query."""
    overlay = overlay if overlay is not None else load_graded_overlay()
    merged: list[EvalTestCase] = []
    for case in cases:
        extra = overlay.get(case.query)
        if not extra:
            merged.append(case)
            continue
        data = case.model_dump()
        data["intent"] = extra.get("intent", case.intent)
        data["graded_sources"] = extra.get("graded_sources", [])
        data["answerable_threshold"] = extra.get(
            "answerable_threshold", case.answerable_threshold
        )
        merged.append(EvalTestCase.model_validate(data))
    return merged


# Loaded once at import; callers may pass an explicit dataset to run_eval_for_mode.
EVAL_DATASET = apply_graded_overlay(load_golden_set())


@dataclass
class QueryResult:
    query: str
    category: str
    expected: list[str]
    retrieved: list[str]
    first_match_rank: int | None  # 1-indexed rank of first match, None if not found
    reciprocal_rank: float
    hit_at_1: bool
    hit_at_3: bool
    hit_at_5: bool
    doc_type: str = "prose"
    intent: str = "unknown"
    has_grades: bool = False
    unique_retrieved: list[str] = field(default_factory=list)
    grades_at_k: list[int] = field(default_factory=list)
    answerable_at_5: bool | None = None
    ndcg_at_5: float | None = None
    map_at_5: float | None = None
    mean_grade_at_5: float | None = None


@dataclass
class EvalReport:
    mode: str
    hit_rate_at_1: float
    hit_rate_at_3: float
    hit_rate_at_5: float
    mrr_at_5: float
    queries: list[QueryResult]
    # Track B aggregates over queries that have graded labels only
    graded_query_count: int = 0
    answerable_at_5: float | None = None
    ndcg_at_5: float | None = None
    map_at_5: float | None = None


def run_eval_for_mode(
    retriever: Retriever,
    mode: str,
    *,
    top_k: int = 5,
    reranker: Reranker | None = None,
    retrieve_k: int | None = None,
    dataset: list[EvalTestCase] | None = None,
) -> EvalReport:
    """Run evaluation for a single retrieval mode.

    The retriever must already be configured for the mode; `mode` is only
    the label under which the report is filed. When a `reranker` is supplied,
    each query over-fetches `retrieve_k` candidates and the reranker trims them
    to `top_k` before scoring — the same Retrieve → Rerank path the pipeline uses.

    `dataset` defaults to the loaded golden set (with graded overlay applied);
    pass an explicit list to eval a subset or a fixture in tests.
    """
    cases = dataset if dataset is not None else EVAL_DATASET
    query_results: list[QueryResult] = []

    for case in cases:
        fetch_k = retrieve_k if (reranker is not None and retrieve_k) else top_k
        result = retriever.retrieve(case.query, top_k=fetch_k)
        if reranker is not None:
            result = reranker.rerank(case.query, result, top_k=top_k)
        retrieved_sources = [chunk.source for chunk in result.chunks]

        first_match_rank = None
        for rank, src in enumerate(retrieved_sources, 1):
            if src in case.expected_sources:
                first_match_rank = rank
                break

        reciprocal_rank = 1.0 / first_match_rank if first_match_rank is not None else 0.0

        graded_fields: dict[str, object] = {
            "intent": case.intent,
            "has_grades": case.has_grades,
        }
        if case.has_grades:
            scored = score_ranking(
                retrieved_sources,
                case.grade_map(),
                k=top_k,
                answerable_threshold=case.answerable_threshold,
            )
            graded_fields.update(
                {
                    "unique_retrieved": scored["unique_retrieved"],
                    "grades_at_k": scored["grades_at_k"],
                    "answerable_at_5": scored["answerable_at_k"],
                    "ndcg_at_5": scored["ndcg_at_k"],
                    "map_at_5": scored["map_at_k"],
                    "mean_grade_at_5": scored["mean_grade_at_k"],
                }
            )

        query_results.append(
            QueryResult(
                query=case.query,
                category=case.category,
                expected=case.expected_sources,
                retrieved=retrieved_sources,
                first_match_rank=first_match_rank,
                reciprocal_rank=reciprocal_rank,
                hit_at_1=first_match_rank == 1,
                hit_at_3=first_match_rank is not None and first_match_rank <= 3,
                hit_at_5=first_match_rank is not None and first_match_rank <= 5,
                doc_type=case.doc_type,
                **graded_fields,  # type: ignore[arg-type]
            )
        )

    num_queries = len(cases)
    hit_rate_at_1 = sum(1 for q in query_results if q.hit_at_1) / num_queries
    hit_rate_at_3 = sum(1 for q in query_results if q.hit_at_3) / num_queries
    hit_rate_at_5 = sum(1 for q in query_results if q.hit_at_5) / num_queries
    mrr_at_5 = sum(q.reciprocal_rank for q in query_results) / num_queries

    graded = [q for q in query_results if q.has_grades]
    graded_n = len(graded)
    answerable = (
        sum(1 for q in graded if q.answerable_at_5) / graded_n if graded_n else None
    )
    ndcg = (
        sum(q.ndcg_at_5 or 0.0 for q in graded) / graded_n if graded_n else None
    )
    map_score = (
        sum(q.map_at_5 or 0.0 for q in graded) / graded_n if graded_n else None
    )

    return EvalReport(
        mode=mode,
        hit_rate_at_1=hit_rate_at_1,
        hit_rate_at_3=hit_rate_at_3,
        hit_rate_at_5=hit_rate_at_5,
        mrr_at_5=mrr_at_5,
        queries=query_results,
        graded_query_count=graded_n,
        answerable_at_5=answerable,
        ndcg_at_5=ndcg,
        map_at_5=map_score,
    )


def _subset_mrr(queries: list[QueryResult], predicate: object) -> tuple[int, float, float]:
    """(count, hit@3 rate, MRR) for the subset of queries matching predicate."""
    sub = [q for q in queries if predicate(q)]  # type: ignore[operator]
    n = len(sub)
    if n == 0:
        return 0, 0.0, 0.0
    hit3 = sum(1 for q in sub if q.hit_at_3) / n
    mrr = sum(q.reciprocal_rank for q in sub) / n
    return n, hit3, mrr


def _doc_type_breakdown(reports: list[EvalReport]) -> list[str]:
    """Per-doc_type (prose vs api-ref) Hit@3 / MRR, the lexical-vs-semantic split."""
    doc_types = sorted({q.doc_type for q in reports[0].queries})
    lines = ["", "## By doc_type (prose vs api-ref)", ""]
    header = ["Retrieval Mode"] + [f"{dt} Hit@3 / MRR (n)" for dt in doc_types]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for r in reports:
        cells = [f"**{r.mode.upper()}**"]
        for dt in doc_types:
            n, hit3, mrr = _subset_mrr(r.queries, lambda q, dt=dt: q.doc_type == dt)
            cells.append(f"{hit3:.0%} / {mrr:.3f} ({n})")
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def generate_comparison_markdown(reports: list[EvalReport]) -> str:
    """Generate a side-by-side comparison report in Markdown."""
    lines = [
        "# Retrieval Performance Comparison Report",
        "",
        "Side-by-side evaluation of Firecrawl documentation search techniques.",
        "",
        "## Summary Metrics (Track A — canonical file Hit)",
        "",
        "| Retrieval Mode | Hit Rate @ 1 | Hit Rate @ 3 | Hit Rate @ 5 | MRR @ 5 |",
        "|---|---|---|---|---|",
    ]

    for r in reports:
        lines.append(
            f"| **{r.mode.upper()}** | {r.hit_rate_at_1:.2%} | {r.hit_rate_at_3:.2%} | "
            f"{r.hit_rate_at_5:.2%} | {r.mrr_at_5:.4f} |"
        )

    if any(r.graded_query_count for r in reports):
        lines.extend(
            [
                "",
                "## Graded Metrics (Track B — answerability)",
                "",
                "| Retrieval Mode | Graded n | Answerable@5 | nDCG@5 | MAP@5 |",
                "|---|---|---|---|---|",
            ]
        )
        for r in reports:
            if not r.graded_query_count:
                lines.append(f"| **{r.mode.upper()}** | 0 | — | — | — |")
                continue
            lines.append(
                f"| **{r.mode.upper()}** | {r.graded_query_count} | "
                f"{(r.answerable_at_5 or 0):.2%} | {(r.ndcg_at_5 or 0):.4f} | "
                f"{(r.map_at_5 or 0):.4f} |"
            )

    lines.extend(_doc_type_breakdown(reports))

    lines.extend(
        [
            "",
            "---",
            "",
            "## Query-by-Query Rank Analysis",
            "",
        ]
    )

    header_cols = ["Query (Category)", "Expected Targets"]
    for r in reports:
        header_cols.append(f"{r.mode.upper()} Rank")
        if r.graded_query_count:
            header_cols.append(f"{r.mode.upper()} Ans/nDCG")

    lines.append("| " + " | ".join(header_cols) + " |")
    lines.append("|" + "|".join(["---"] * len(header_cols)) + "|")

    for idx in range(len(reports[0].queries)):
        q_res = reports[0].queries[idx]
        cols = [
            f'"{q_res.query}" *({q_res.category})*',
            ", ".join(q_res.expected),
        ]
        for r in reports:
            res = r.queries[idx]
            rank_str = (
                str(res.first_match_rank)
                if res.first_match_rank is not None
                else "miss"
            )
            cols.append(rank_str)
            if r.graded_query_count:
                if res.has_grades and res.ndcg_at_5 is not None:
                    ans = "Y" if res.answerable_at_5 else "N"
                    cols.append(f"{ans}/{res.ndcg_at_5:.3f}")
                else:
                    cols.append("—")
        lines.append("| " + " | ".join(cols) + " |")

    return "\n".join(lines)


def write_eval_reports(reports: list[EvalReport], output_dir: Path) -> None:
    """Write metrics reports to files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "eval_results.json"
    raw_data = {r.mode: asdict(r) for r in reports}
    json_path.write_text(json.dumps(raw_data, indent=2), encoding="utf-8")

    md_path = output_dir / "eval_report.md"
    md_path.write_text(generate_comparison_markdown(reports), encoding="utf-8")
