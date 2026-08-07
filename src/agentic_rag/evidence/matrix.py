"""Experiment matrix profiles for the retrieval evidence track."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentSpec:
    chunker: str
    mode: str
    reranker: str
    split: str


OFFLINE_PROFILE: list[ExperimentSpec] = [
    # Chunking A/B on the historical 12-query subset
    ExperimentSpec("fixed_lines", "bm25", "off", "anchor_12"),
    ExperimentSpec("header_aware", "bm25", "off", "anchor_12"),
    ExperimentSpec("header_aware_split", "bm25", "off", "anchor_12"),
    ExperimentSpec("document", "bm25", "off", "anchor_12"),
    ExperimentSpec("fixed_lines", "grep", "off", "anchor_12"),
    # Full harness BM25 baselines
    ExperimentSpec("fixed_lines", "bm25", "off", "harness_74"),
    ExperimentSpec("header_aware", "bm25", "off", "harness_74"),
    ExperimentSpec("header_aware_split", "bm25", "off", "harness_74"),
    ExperimentSpec("document", "bm25", "off", "harness_74"),
]

API_PROFILE: list[ExperimentSpec] = [
    ExperimentSpec("header_aware_split", "dense", "off", "anchor_12"),
    ExperimentSpec("header_aware_split", "hybrid_rrf", "off", "anchor_12"),
    ExperimentSpec("header_aware_split", "hybrid_score", "off", "anchor_12"),
    ExperimentSpec("header_aware_split", "bm25", "flashrank", "anchor_12"),
    ExperimentSpec("header_aware_split", "hybrid_rrf", "flashrank", "anchor_12"),
    ExperimentSpec("header_aware_split", "dense", "off", "harness_74"),
    ExperimentSpec("header_aware_split", "hybrid_rrf", "off", "harness_74"),
    ExperimentSpec("header_aware_split", "hybrid_rrf", "flashrank", "harness_74"),
    ExperimentSpec("document", "dense", "off", "anchor_12"),
    ExperimentSpec("document", "hybrid_rrf", "off", "anchor_12"),
]

# Passage-quality A/B: section-sensitive spans, dense-only, no rerank.
SPAN_DENSE_PROFILE: list[ExperimentSpec] = [
    ExperimentSpec("fixed_lines", "dense", "off", "span_sensitive"),
    ExperimentSpec("header_aware", "dense", "off", "span_sensitive"),
    ExperimentSpec("header_aware_split", "dense", "off", "span_sensitive"),
    ExperimentSpec("document", "dense", "off", "span_sensitive"),
    ExperimentSpec("fixed_lines", "bm25", "off", "span_sensitive"),
    ExperimentSpec("header_aware", "bm25", "off", "span_sensitive"),
    ExperimentSpec("header_aware_split", "bm25", "off", "span_sensitive"),
]

PROFILES: dict[str, list[ExperimentSpec]] = {
    "offline": OFFLINE_PROFILE,
    "api": API_PROFILE,
    "span_dense": SPAN_DENSE_PROFILE,
    "full": OFFLINE_PROFILE + API_PROFILE + SPAN_DENSE_PROFILE,
}


def run_id_for(spec: ExperimentSpec, *, grade: str, snapshot_id: str) -> str:
    prefix = "report" if grade == "report" else "diag"
    return (
        f"{prefix}__{snapshot_id}__{spec.chunker}__{spec.mode}__"
        f"{spec.reranker}__{spec.split}"
    )
