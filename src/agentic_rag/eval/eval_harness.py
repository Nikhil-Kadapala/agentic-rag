"""Retrieval Evaluation Harness.

Defines the evaluation dataset (ground-truth queries and expected target documents)
and computes Hit Rate@K and MRR@K metrics across different retrieval modes.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from agentic_rag.reranker.base import Reranker
from agentic_rag.retriever.base import Retriever


class EvalTestCase(BaseModel):
    """Ground truth query and its expected source documents.

    `doc_type` ("prose" | "api-ref") marks whether the gold doc is answerable
    via prose or is YAML/OpenAPI-heavy — the split that separates lexical-
    from semantic-friendly queries. `origin` ("anchor" | "synthetic") tracks
    hand-curated vs LLM-generated cases; `verified` flags human sign-off.
    """

    query: str
    expected_sources: list[str] = Field(default_factory=list)
    category: str
    doc_type: str = "prose"
    origin: str = "anchor"
    verified: bool = True


GOLDEN_SET_PATH = Path(__file__).with_name("golden_set.json")


def load_golden_set(path: Path = GOLDEN_SET_PATH) -> list[EvalTestCase]:
    """Load the retrieval golden set from its JSON file.

    The JSON is the source of truth (see golden_set.json). Kept as data, not
    code, so the set can grow to hundreds of cases without churning this module.
    """
    payload = json.loads(path.read_text())
    return [EvalTestCase.model_validate(case) for case in payload["cases"]]


# Loaded once at import; callers may pass an explicit dataset to run_eval_for_mode.
EVAL_DATASET = load_golden_set()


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


@dataclass
class EvalReport:
    mode: str
    hit_rate_at_1: float
    hit_rate_at_3: float
    hit_rate_at_5: float
    mrr_at_5: float
    queries: list[QueryResult]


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

    `dataset` defaults to the loaded golden set; pass an explicit list to eval a
    subset (e.g. anchors only) or a fixture in tests.
    """
    cases = dataset if dataset is not None else EVAL_DATASET
    query_results = []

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
            )
        )
        
    num_queries = len(cases)
    hit_rate_at_1 = sum(1 for q in query_results if q.hit_at_1) / num_queries
    hit_rate_at_3 = sum(1 for q in query_results if q.hit_at_3) / num_queries
    hit_rate_at_5 = sum(1 for q in query_results if q.hit_at_5) / num_queries
    mrr_at_5 = sum(q.reciprocal_rank for q in query_results) / num_queries
    
    return EvalReport(
        mode=mode,
        hit_rate_at_1=hit_rate_at_1,
        hit_rate_at_3=hit_rate_at_3,
        hit_rate_at_5=hit_rate_at_5,
        mrr_at_5=mrr_at_5,
        queries=query_results,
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
        "## Summary Metrics",
        "",
        "| Retrieval Mode | Hit Rate @ 1 | Hit Rate @ 3 | Hit Rate @ 5 | MRR @ 5 |",
        "|---|---|---|---|---|",
    ]

    for r in reports:
        lines.append(
            f"| **{r.mode.upper()}** | {r.hit_rate_at_1:.2%} | {r.hit_rate_at_3:.2%} | "
            f"{r.hit_rate_at_5:.2%} | {r.mrr_at_5:.4f} |"
        )

    lines.extend(_doc_type_breakdown(reports))

    lines.extend([
        "",
        "---",
        "",
        "## Query-by-Query Rank Analysis",
        "",
    ])
    
    # Combined table per query
    header_cols = ["Query (Category)", "Expected Targets"]
    for r in reports:
        header_cols.append(f"{r.mode.upper()} Rank")
    
    lines.append("| " + " | ".join(header_cols) + " |")
    lines.append("|" + "|".join(["---"] * len(header_cols)) + "|")
    
    # Sort or iterate queries
    for idx in range(len(reports[0].queries)):
        q_res = reports[0].queries[idx]
        cols = [
            f"\"{q_res.query}\" *({q_res.category})*",
            ", ".join(q_res.expected),
        ]
        for r in reports:
            res = r.queries[idx]
            rank_str = str(res.first_match_rank) if res.first_match_rank is not None else "❌ (Not Found)"
            cols.append(rank_str)
        lines.append("| " + " | ".join(cols) + " |")
        
    return "\n".join(lines)


def write_eval_reports(reports: list[EvalReport], output_dir: Path) -> None:
    """Write metrics reports to files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save raw json results
    json_path = output_dir / "eval_results.json"
    raw_data = {r.mode: asdict(r) for r in reports}
    json_path.write_text(json.dumps(raw_data, indent=2), encoding="utf-8")
    
    # Save Markdown report
    md_path = output_dir / "eval_report.md"
    md_path.write_text(generate_comparison_markdown(reports), encoding="utf-8")
