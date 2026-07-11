"""Tests for the offline indexer: seam orchestration + manifest provenance."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_rag.chunker import MarkdownChunker
from agentic_rag.indexer import IndexBuildError, build_index
from agentic_rag.vectorstore import JsonVectorStore, load_manifest


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)


@pytest.fixture
def docs_dir(tmp_path: Path) -> Path:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "scrape.md").write_text("# Scrape\n\nExtract markdown from a page.\n")
    (docs / "map.md").write_text("# Map\n\nDiscover URLs on a site.\n")
    return docs


def test_build_index_writes_manifest_next_to_artifact(
    docs_dir: Path, tmp_path: Path
) -> None:
    index_path = tmp_path / "indexes" / "test" / "json" / "index.json"
    result = build_index(docs_dir, index_path, no_embeddings=True, verbose=False)

    manifest = load_manifest(index_path)
    assert manifest is not None
    assert manifest.corpus == str(docs_dir)
    assert manifest.store == "json"
    assert manifest.chunker == "markdown"
    assert manifest.max_chunk_tokens == 1800
    assert manifest.chunk_overlap_ratio == 0.15
    # Dummy-zero build: no embedder recorded, no dims.
    assert manifest.embedder is None
    assert manifest.embedding_model is None
    assert manifest.embedding_dims == 0
    assert manifest.files == 2
    assert manifest.chunks == result.chunks


def test_build_index_uses_injected_chunker_and_store(
    docs_dir: Path, tmp_path: Path
) -> None:
    index_path = tmp_path / "index.json"

    class CountingChunker(MarkdownChunker):
        name = "counting"
        calls = 0

        def chunk(self, content: str, source: str):  # type: ignore[no-untyped-def]
            CountingChunker.calls += 1
            return super().chunk(content, source)

    build_index(
        docs_dir,
        index_path,
        no_embeddings=True,
        chunker=CountingChunker(),
        store=JsonVectorStore(index_path),
        verbose=False,
    )

    assert CountingChunker.calls == 2  # one per markdown file
    manifest = load_manifest(index_path)
    assert manifest is not None
    assert manifest.chunker == "counting"


def test_build_index_missing_docs_raises(tmp_path: Path) -> None:
    with pytest.raises(IndexBuildError, match="does not exist"):
        build_index(tmp_path / "nope", tmp_path / "index.json", verbose=False)


def test_build_index_empty_corpus_raises(tmp_path: Path) -> None:
    empty = tmp_path / "docs"
    empty.mkdir()
    with pytest.raises(IndexBuildError, match="no markdown chunks"):
        build_index(empty, tmp_path / "index.json", verbose=False)