"""End-to-end tests for the per-stage CLI envelope contract.

Each stage command must print exactly one StageResult JSON envelope on stdout
(logs on stderr), thread trace ids across piped stages, and exit 0/1 for
OK/ERROR envelopes.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

import agentic_rag.generator as generator_pkg
from agentic_rag.cli import main
from agentic_rag.core.types import GenerationResult, RetrievalResult
from agentic_rag.generator.base import Generator
from agentic_rag.indexer import build_index


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests hermetic: no real Gemini key, no real docs/index paths."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)


@pytest.fixture
def docs_dir(tmp_path: Path) -> Path:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "scrape.md").write_text(
        "# Scrape\n\nUse the scrape endpoint to extract markdown from a page.\n"
    )
    (docs / "map.md").write_text(
        "# Map\n\nThe map endpoint discovers and lists URLs on a website.\n"
    )
    return docs


@pytest.fixture
def index_env(
    docs_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Build a BM25-only index and point Settings at it via env vars."""
    index_path = tmp_path / "index.json"
    build_index(docs_dir, index_path, no_embeddings=True, verbose=False)
    monkeypatch.setenv("AGENTIC_RAG_INDEX_PATH", str(index_path))
    return index_path


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    code = main(argv)
    out = capsys.readouterr().out
    return code, json.loads(out)


class FakeGenerator(Generator):
    name: ClassVar[str] = "gemini"

    def __init__(self, *, api_key: str | None = None, model: str = "fake") -> None:
        self.model = model

    def generate(self, query: str, retrieval: RetrievalResult) -> GenerationResult:
        return GenerationResult(answer=f"answer to {query}", sources=retrieval.chunks)


def test_search_emits_ok_envelope(index_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, envelope = _run(["search", "scrape a page", "--mode", "bm25", "--top-k", "2"], capsys)

    assert code == 0
    assert envelope["stage"] == "search"
    assert envelope["status"] == "ok"
    assert envelope["data"]["query"] == "scrape a page"
    assert envelope["data"]["chunks"]
    assert envelope["trace_id"] and envelope["span_id"]
    assert "latency_ms" in envelope["metrics"]


def test_search_missing_index_emits_error_envelope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AGENTIC_RAG_INDEX_PATH", str(tmp_path / "missing.json"))
    code, envelope = _run(["search", "anything", "--mode", "bm25"], capsys)

    assert code == 1
    assert envelope["stage"] == "search"
    assert envelope["status"] == "error"
    assert envelope["errors"]


def test_index_command_emits_stats_envelope(
    docs_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    index_path = tmp_path / "index.json"
    monkeypatch.setenv("AGENTIC_RAG_INDEX_PATH", str(index_path))
    code, envelope = _run(
        ["index", "--docs-dir", str(docs_dir), "--no-embeddings", "--quiet"], capsys
    )

    assert code == 0
    assert envelope["stage"] == "index"
    assert envelope["status"] == "ok"
    assert envelope["data"]["files"] == 2
    assert envelope["data"]["embedded"] is False
    assert index_path.exists()
    assert (index_path.parent / "manifest.json").exists()


def test_rerank_pipes_from_search_and_threads_trace(
    index_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, search_env = _run(
        ["search", "map endpoint", "--mode", "bm25", "--trace-id", "trace-abc"], capsys
    )
    assert code == 0
    assert search_env["trace_id"] == "trace-abc"

    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(search_env)))
    code, rerank_env = _run(["rerank", "--top-k", "1"], capsys)

    assert code == 0
    assert rerank_env["stage"] == "rerank"
    assert rerank_env["status"] == "ok"
    # Trace inherited from upstream; upstream span becomes the parent.
    assert rerank_env["trace_id"] == "trace-abc"
    assert rerank_env["parent_span_id"] == search_env["span_id"]
    assert len(rerank_env["data"]["chunks"]) == 1
    assert rerank_env["data"]["query"] == "map endpoint"


def test_rerank_accepts_bare_retrieval_result(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    retrieval = {
        "query": "q",
        "chunks": [
            {"source": "a.md", "line_start": 1, "line_end": 2, "text": "t", "score": 1.0},
            {"source": "b.md", "line_start": 1, "line_end": 2, "text": "t", "score": 0.5},
        ],
    }
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(retrieval)))
    code, envelope = _run(["rerank", "--top-k", "1", "--trace-id", "t-9"], capsys)

    assert code == 0
    assert envelope["trace_id"] == "t-9"
    assert envelope["parent_span_id"] is None
    assert len(envelope["data"]["chunks"]) == 1


def test_rerank_rejects_failed_upstream_envelope(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    failed = {
        "stage": "search",
        "status": "error",
        "data": None,
        "metrics": {},
        "trace_id": "t-1",
        "span_id": "s-1",
        "parent_span_id": None,
        "errors": ["index missing"],
    }
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(failed)))
    code, envelope = _run(["rerank"], capsys)

    assert code == 1
    assert envelope["status"] == "error"
    assert "upstream stage 'search' failed" in envelope["errors"][0]


def test_rerank_empty_stdin_is_error_envelope(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    code, envelope = _run(["rerank"], capsys)

    assert code == 1
    assert envelope["stage"] == "rerank"
    assert envelope["status"] == "error"


def test_generate_pipes_from_rerank_envelope(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(generator_pkg._GENERATORS, "gemini", FakeGenerator)
    upstream = {
        "stage": "rerank",
        "status": "ok",
        "data": {
            "query": "what does map do",
            "chunks": [
                {"source": "map.md", "line_start": 1, "line_end": 3, "text": "maps", "score": 1.0}
            ],
        },
        "metrics": {},
        "trace_id": "t-2",
        "span_id": "s-2",
        "parent_span_id": "s-1",
        "errors": [],
    }
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(upstream)))
    code, envelope = _run(["generate"], capsys)

    assert code == 0
    assert envelope["stage"] == "generate"
    assert envelope["status"] == "ok"
    assert envelope["trace_id"] == "t-2"
    assert envelope["parent_span_id"] == "s-2"
    assert envelope["data"]["answer"] == "answer to what does map do"
    assert envelope["data"]["sources"]


def test_explicit_trace_id_overrides_upstream(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    retrieval = {"query": "q", "chunks": []}
    upstream = {
        "stage": "search",
        "status": "ok",
        "data": retrieval,
        "metrics": {},
        "trace_id": "old-trace",
        "span_id": "s-1",
        "parent_span_id": None,
        "errors": [],
    }
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(upstream)))
    code, envelope = _run(["rerank", "--trace-id", "new-trace"], capsys)

    assert code == 0
    assert envelope["trace_id"] == "new-trace"
    assert envelope["parent_span_id"] == "s-1"


def test_pretty_flag_indents_envelope(
    index_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["search", "scrape", "--mode", "bm25", "--pretty"])
    out = capsys.readouterr().out
    assert code == 0
    assert out.startswith("{\n")
    assert json.loads(out)["stage"] == "search"


def test_bare_query_routes_to_ask(
    index_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["how do I scrape a page", "--retrieve-only", "--mode", "bm25"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Retrieved" in out
