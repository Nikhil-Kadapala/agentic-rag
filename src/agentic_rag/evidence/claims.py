"""TASKS.md retrieval claim catalog for evidence reconciliation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ClaimStatus = Literal["reproduced", "partially_reproduced", "not_reproduced", "deferred"]


class Claim(BaseModel):
    id: str
    date: str
    summary: str
    required_chunkers: list[str] = Field(default_factory=list)
    required_modes: list[str] = Field(default_factory=list)
    required_rerankers: list[str] = Field(default_factory=list)
    preferred_split: str = "anchor_12"
    status_if_missing: ClaimStatus = "not_reproduced"
    notes: str = ""


RETRIEVAL_CLAIMS: list[Claim] = [
    Claim(
        id="2026-06-19-retrieval-accuracy",
        date="06/19",
        summary="CLI RAG chatbot retrieval accuracy measured over a knowledge base",
        required_chunkers=["header_aware_split", "header_aware", "fixed_lines"],
        required_modes=["bm25"],
        required_rerankers=["off"],
        preferred_split="harness_74",
        notes="Any report-grade BM25/dense/hybrid run on harness_74 satisfies the retrieval half.",
    ),
    Claim(
        id="2026-06-19-faithfulness",
        date="06/19",
        summary="Faithfulness of generated answers measured",
        status_if_missing="deferred",
        notes="Generation-stage metric; deferred until retrieval evidence is frozen.",
    ),
    Claim(
        id="2026-06-26-chunking-comparison",
        date="06/26",
        summary="Fixed-length vs header/semantic chunking compared on retrieval metrics",
        required_chunkers=["fixed_lines", "header_aware"],
        required_modes=["bm25"],
        required_rerankers=["off"],
        preferred_split="anchor_12",
    ),
    Claim(
        id="2026-07-03-header-aware-gains",
        date="07/03",
        summary="Header-aware chunking improved HR@1/HR@5/MRR vs naive line-range baseline",
        required_chunkers=["fixed_lines", "header_aware"],
        required_modes=["bm25", "dense", "hybrid_rrf"],
        required_rerankers=["off"],
        preferred_split="anchor_12",
        notes="Historical numbers: HR@1 ~33%→66.67%, HR@5 ~58%→91.67%, MRR@5 ~0.38→0.7778.",
    ),
    Claim(
        id="2026-07-10-mode-rerank-matrix",
        date="07/10",
        summary="BM25 / dense / hybrid RRF evaluated with and without reranker",
        required_chunkers=["header_aware_split"],
        required_modes=["bm25", "dense", "hybrid_rrf"],
        required_rerankers=["off", "flashrank"],
        preferred_split="harness_74",
    ),
    Claim(
        id="2026-07-10-golden-set-size",
        date="07/10",
        summary="Evaluation used a ~75-example golden set",
        required_chunkers=["header_aware_split"],
        required_modes=["bm25"],
        required_rerankers=["off"],
        preferred_split="harness_74",
        notes="Repository set has 74 cases; claim is partially reproduced with documented correction.",
    ),
    Claim(
        id="2026-07-17-hybrid-config",
        date="07/17",
        summary="Balanced hybrid retrieval config selected for the use case",
        required_chunkers=["header_aware_split"],
        required_modes=["hybrid_rrf", "hybrid_score"],
        required_rerankers=["off"],
        preferred_split="harness_74",
    ),
    Claim(
        id="2026-07-24-no-chunking",
        date="07/24",
        summary="No-chunking / document-level embedding compared to header-aware chunking",
        required_chunkers=["document", "header_aware_split"],
        required_modes=["bm25"],
        required_rerankers=["off"],
        preferred_split="anchor_12",
        notes="OKF/YAML frontmatter itself is unsupported; document chunker is the control.",
    ),
    Claim(
        id="2026-07-17-okf",
        date="07/17",
        summary="Knowledge base extended to Google OKF with YAML frontmatter",
        status_if_missing="not_reproduced",
        notes="No OKF schema, frontmatter parser, or bundle exists in this repository.",
    ),
]


def claims_by_id() -> dict[str, Claim]:
    return {c.id: c for c in RETRIEVAL_CLAIMS}
