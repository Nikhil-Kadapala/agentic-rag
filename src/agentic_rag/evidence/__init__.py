"""Retrieval evidence track: corpus snapshots, registries, experiment runs, reports."""

from __future__ import annotations

from agentic_rag.evidence.claims import RETRIEVAL_CLAIMS
from agentic_rag.evidence.corpus import create_snapshot, load_snapshot, verify_snapshot
from agentic_rag.evidence.registry import build_registry, load_split_cases
from agentic_rag.evidence.report import generate_claim_report
from agentic_rag.evidence.runner import rescore_runs, run_experiment, run_matrix

__all__ = [
    "RETRIEVAL_CLAIMS",
    "build_registry",
    "create_snapshot",
    "generate_claim_report",
    "load_snapshot",
    "load_split_cases",
    "rescore_runs",
    "run_experiment",
    "run_matrix",
    "verify_snapshot",
]
