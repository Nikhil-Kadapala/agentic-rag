"""Integrity tests for checked-in golden eval datasets."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evals" / "firecrawl_golden.jsonl"
MANIFEST = ROOT / "evals" / "manifest.json"
DOCS_ROOT = ROOT / "docs"


def _load_cases() -> list[dict[str, object]]:
    return [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines()]


def test_firecrawl_golden_dataset_matches_manifest_counts() -> None:
    cases = _load_cases()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    assert len(cases) == manifest["case_count"]
    assert sum(1 for case in cases if case["difficulty"] == "source_coverage") == manifest[
        "source_coverage_case_count"
    ]
    assert sum(1 for case in cases if case["difficulty"] == "multi_source") == manifest[
        "multi_source_case_count"
    ]


def test_firecrawl_golden_dataset_has_valid_schema_and_sources() -> None:
    cases = _load_cases()
    seen_ids: set[str] = set()

    for case in cases:
        assert isinstance(case["id"], str)
        assert case["id"] not in seen_ids
        seen_ids.add(case["id"])

        assert isinstance(case["query"], str)
        assert case["query"].strip()

        expected_sources = case["expected_sources"]
        assert isinstance(expected_sources, list)
        assert expected_sources

        expected_answer_contains = case["expected_answer_contains"]
        assert isinstance(expected_answer_contains, list)
        assert expected_answer_contains

        for source in expected_sources:
            assert isinstance(source, str)
            assert (DOCS_ROOT / source).is_file(), source
