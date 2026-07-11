"""Tests for the VectorStore seam and the JSON backend."""

from pathlib import Path

import pytest

from agentic_rag.vectorstore import (
    IndexEntry,
    IndexManifest,
    JsonVectorStore,
    SearchIndex,
    VectorStore,
    load_manifest,
    make_vector_store,
    save_manifest,
    tokenize,
)


def _sample_index() -> SearchIndex:
    return SearchIndex(
        entries=[
            IndexEntry(
                id="chunk_0",
                source="a.md",
                headers=["H"],
                text="hello world",
                line_start=1,
                line_end=2,
                tokens=["hello", "world"],
                token_estimate=2,
            )
        ],
        embeddings=[[0.1, 0.2, 0.3]],
    )


def test_json_store_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    store = JsonVectorStore(path)
    index = _sample_index()

    store.save(index)
    assert path.exists()

    loaded = store.load()
    assert loaded == index


def test_json_store_creates_parent_dirs(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "dir" / "index.json"
    JsonVectorStore(path).save(_sample_index())
    assert path.exists()


def test_json_store_load_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        JsonVectorStore(tmp_path / "missing.json").load()


def test_make_vector_store_returns_json(tmp_path: Path) -> None:
    store = make_vector_store("json", path=tmp_path / "index.json")
    assert isinstance(store, VectorStore)
    assert store.name == "json"


def test_make_vector_store_unknown_raises() -> None:
    with pytest.raises(KeyError):
        make_vector_store("weaviate")


def _sample_manifest() -> IndexManifest:
    return IndexManifest(
        corpus="docs/firecrawl",
        store="json",
        chunker="markdown",
        max_chunk_tokens=1800,
        chunk_overlap_ratio=0.15,
        embedder="gemini",
        embedding_model="gemini-embedding-001",
        embedding_dims=3072,
        files=2,
        chunks=10,
        built_at="2026-07-11T00:00:00+00:00",
    )


def test_manifest_roundtrip_next_to_index(tmp_path: Path) -> None:
    index_path = tmp_path / "firecrawl" / "json" / "index.json"
    manifest = _sample_manifest()

    written = save_manifest(manifest, index_path)
    assert written == index_path.parent / "manifest.json"
    assert load_manifest(index_path) == manifest


def test_load_manifest_missing_returns_none(tmp_path: Path) -> None:
    assert load_manifest(tmp_path / "index.json") is None


def test_tokenize_lowercases_and_strips_punctuation() -> None:
    assert tokenize("Scrape a Web-Page, using firecrawl-py!") == [
        "scrape",
        "web-page",
        "using",
        "firecrawl-py",
    ]
