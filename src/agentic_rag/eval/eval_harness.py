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
    """Ground truth query and its expected source documents."""

    query: str
    expected_sources: list[str] = Field(default_factory=list)
    category: str


# 12 representative queries representing various search behaviors over the Firecrawl docs
EVAL_DATASET = [
    EvalTestCase(
        query="how to scrape a webpage",
        expected_sources=["features/scrape.md"],
        category="Concept",
    ),
    EvalTestCase(
        query="what is the crawl endpoint",
        expected_sources=["api-reference/endpoint/crawl-post.md"],
        category="API",
    ),
    EvalTestCase(
        query="how do I use map search",
        expected_sources=["features/map.md", "api-reference/endpoint/map.md"],
        category="API",
    ),
    EvalTestCase(
        query="connect firecrawl to dify",
        expected_sources=["developer-guides/workflow-automation/dify.md"],
        category="Integration",
    ),
    EvalTestCase(
        query="python sdk get started",
        expected_sources=["quickstarts/python.md", "sdks/overview.md"],
        category="SDK",
    ),
    EvalTestCase(
        query="how to set up mcp server",
        expected_sources=["mcp-server.md"],
        category="Server",
    ),
    EvalTestCase(
        query="what is lockdown mode",
        expected_sources=["features/lockdown.md"],
        category="Concept",
    ),
    EvalTestCase(
        query="error codes and rate limit guidance",
        expected_sources=["api-reference/errors.md"],
        category="Concept",
    ),
    EvalTestCase(
        query="browser interact playwright execution",
        expected_sources=["features/interact.md", "api-reference/endpoint/browser-execute.md"],
        category="Advanced",
    ),
    EvalTestCase(
        query="how to generate brand style guides",
        expected_sources=["developer-guides/cookbooks/brand-style-guide-generator-cookbook.md"],
        category="Cookbook",
    ),
    EvalTestCase(
        query="scrape amazon products",
        expected_sources=["developer-guides/common-sites/amazon.md"],
        category="Guide",
    ),
    EvalTestCase(
        query="what is fire-1 extract agent",
        expected_sources=["agents/fire-1-extract.md"],
        category="Agent",
    ),
]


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
) -> EvalReport:
    """Run evaluation for a single retrieval mode.

    The retriever must already be configured for the mode; `mode` is only
    the label under which the report is filed. When a `reranker` is supplied,
    each query over-fetches `retrieve_k` candidates and the reranker trims them
    to `top_k` before scoring — the same Retrieve → Rerank path the pipeline uses.
    """
    query_results = []

    for case in EVAL_DATASET:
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
            )
        )
        
    num_queries = len(EVAL_DATASET)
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
