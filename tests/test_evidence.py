"""Tests for the retrieval evidence track."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_rag.evidence.chunkers import (
    DocumentChunker,
    FixedLineChunker,
    HeaderAwareNoSplitChunker,
    make_evidence_chunker,
)
from agentic_rag.evidence.claims import RETRIEVAL_CLAIMS
from agentic_rag.evidence.corpus import create_snapshot, verify_snapshot
from agentic_rag.evidence.matrix import (
    OFFLINE_PROFILE,
    SPAN_DENSE_PROFILE,
    run_id_for,
    ExperimentSpec,
)
from agentic_rag.evidence.registry import build_registry, load_split_cases
from agentic_rag.evidence.report import generate_claim_report
from agentic_rag.evidence.runner import run_experiment


@pytest.fixture()
def tiny_corpus(tmp_path: Path) -> Path:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text(
        "# Alpha\n\n## Install\n\nInstall the SDK.\n\n## Scrape\n\nScrape a page.\n",
        encoding="utf-8",
    )
    (docs / "b.md").write_text(
        "# Beta\n\nCrawl the site with the crawl endpoint.\n",
        encoding="utf-8",
    )
    return docs


def test_fixed_line_chunker_windows() -> None:
    chunker = FixedLineChunker(window_lines=3, overlap_lines=1)
    content = "\n".join(f"line{i}" for i in range(1, 8))
    chunks = chunker.chunk(content, "x.md")
    assert chunks[0].line_start == 1
    assert chunks[0].line_end == 3
    assert chunks[1].line_start == 3  # overlap
    assert all(c.headers == [] for c in chunks)


def test_document_chunker_one_chunk() -> None:
    chunks = DocumentChunker().chunk("a\nb\nc\n", "doc.md")
    assert len(chunks) == 1
    assert chunks[0].line_end == 3


def test_header_aware_no_split_keeps_sections() -> None:
    text = "# Title\n\n## A\n\nbody a\n\n## B\n\nbody b\n"
    chunks = HeaderAwareNoSplitChunker().chunk(text, "t.md")
    assert len(chunks) >= 2
    assert any("A" in h for c in chunks for h in c.headers)


def test_make_evidence_chunker_unknown() -> None:
    with pytest.raises(KeyError, match="Unknown evidence chunker"):
        make_evidence_chunker("nope")


def test_snapshot_and_verify(tiny_corpus: Path, tmp_path: Path) -> None:
    evidence_root = tmp_path / "evidence"
    manifest = create_snapshot(
        tiny_corpus, snapshot_id="test-snap", evidence_root=evidence_root
    )
    assert manifest.file_count == 2
    assert verify_snapshot(manifest) == []
    # Drift detection
    (tiny_corpus / "a.md").write_text("# changed\n", encoding="utf-8")
    problems = verify_snapshot(manifest)
    assert any("hash mismatch" in p for p in problems)


def test_build_registry_splits(tmp_path: Path) -> None:
    repo = Path.cwd()
    evidence_root = tmp_path / "evidence"
    registry = build_registry(repo_root=repo, evidence_root=evidence_root)
    assert registry.case_count >= 74
    anchor = load_split_cases("anchor_12", evidence_root=evidence_root)
    harness = load_split_cases("harness_74", evidence_root=evidence_root)
    assert len(anchor) == 12
    assert len(harness) == 74
    assert (evidence_root / "datasets" / "registry.json").exists()


def test_run_id_stable() -> None:
    spec = ExperimentSpec("fixed_lines", "bm25", "off", "anchor_12")
    assert run_id_for(spec, grade="report", snapshot_id="snap1").startswith("report__snap1__")


def test_offline_profile_nonempty() -> None:
    assert len(OFFLINE_PROFILE) >= 4
    assert all(s.reranker == "off" for s in OFFLINE_PROFILE)


def test_span_dense_profile() -> None:
    assert len(SPAN_DENSE_PROFILE) >= 4
    assert all(s.split == "span_sensitive" for s in SPAN_DENSE_PROFILE)
    assert any(s.mode == "dense" for s in SPAN_DENSE_PROFILE)


def test_claims_catalog_covers_dates() -> None:
    dates = {c.date for c in RETRIEVAL_CLAIMS}
    assert {"06/19", "06/26", "07/03", "07/10", "07/17", "07/24"} <= dates


def test_run_experiment_bm25_diag(tiny_corpus: Path, tmp_path: Path) -> None:
    repo = Path.cwd()
    evidence_root = tmp_path / "evidence"
    create_snapshot(tiny_corpus, snapshot_id="t1", evidence_root=evidence_root)
    build_registry(repo_root=repo, evidence_root=evidence_root)

    # Tiny custom split pointing at first harness case
    unified = json.loads(
        (evidence_root / "datasets" / "cases" / "unified_index.json").read_text()
    )
    first_id = next(iter(unified["by_id"]))
    # Rewrite expected source to our tiny corpus file so hits are possible
    case = unified["by_id"][first_id]
    case["expected_sources"] = ["a.md"]
    case["query"] = "Install the SDK"
    unified["by_id"][first_id] = case
    (evidence_root / "datasets" / "cases" / "unified_index.json").write_text(
        json.dumps(unified), encoding="utf-8"
    )
    (evidence_root / "datasets" / "splits" / "tiny.json").write_text(
        json.dumps({"name": "tiny", "case_ids": [first_id], "description": "test"}),
        encoding="utf-8",
    )

    run_dir = run_experiment(
        ExperimentSpec("fixed_lines", "bm25", "off", "tiny"),
        grade="diag",
        corpus_dir=tiny_corpus,
        evidence_root=evidence_root,
        repo_root=repo,
        snapshot_id="t1",
        verbose=False,
    )
    assert (run_dir / "run_manifest.json").exists()
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "results.per_query.jsonl").exists()
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["n_queries"] == 1


def test_generate_claim_report_empty_runs(tmp_path: Path) -> None:
    evidence_root = tmp_path / "evidence"
    (evidence_root / "runs").mkdir(parents=True)
    out = generate_claim_report(evidence_root=evidence_root, repo_root=Path.cwd())
    assert out.exists()
    html = out.read_text(encoding="utf-8")
    assert "Retrieval Evidence Report" in html
    claims = json.loads((evidence_root / "reports" / "claims.json").read_text())
    assert claims["summary"]["deferred"] >= 1
