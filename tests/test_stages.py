"""Tests for the Stage wrappers that back the per-stage CLI."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from agentic_rag.core.registry import default_registry
from agentic_rag.core.stage import StageStatus, TraceContext
from agentic_rag.core.types import (
    DocChunk,
    GenerationResult,
    IndexingResult,
    RetrievalResult,
)
from agentic_rag.generator.base import Generator
from agentic_rag.reranker.base import IdentityReranker
from agentic_rag.retriever.base import Retriever
from agentic_rag.stages import (
    GenerateInput,
    GenerateStage,
    IndexInput,
    IndexStage,
    RerankInput,
    RerankStage,
    SearchInput,
    SearchStage,
)

TRACE = TraceContext(trace_id="trace-1")


def _chunks(n: int) -> list[DocChunk]:
    return [
        DocChunk(source=f"doc_{i}.md", line_start=1, line_end=5, text=f"chunk {i}", score=1.0 - i * 0.1)
        for i in range(n)
    ]


class FakeRetriever(Retriever):
    name: ClassVar[str] = "fake"

    def __init__(self, chunks: list[DocChunk]) -> None:
        self._chunks = chunks

    def retrieve(self, query: str, *, top_k: int = 5) -> RetrievalResult:
        return RetrievalResult(query=query, chunks=self._chunks[:top_k])


class FakeGenerator(Generator):
    name: ClassVar[str] = "fake"

    def generate(self, query: str, retrieval: RetrievalResult) -> GenerationResult:
        return GenerationResult(answer=f"answer to {query}", sources=retrieval.chunks)


def test_all_four_stages_are_registered() -> None:
    names = default_registry().names()
    for expected in ("index", "search", "rerank", "generate"):
        assert expected in names


async def test_search_stage_emits_ok_envelope_with_retrieval() -> None:
    stage = SearchStage(retriever=FakeRetriever(_chunks(3)))
    result = await stage.run(SearchInput(query="how to scrape", top_k=2), trace=TRACE)

    assert result.status is StageStatus.OK
    assert result.stage == "search"
    assert result.trace_id == "trace-1"
    assert result.data is not None
    assert result.data.query == "how to scrape"
    assert len(result.data.chunks) == 2


async def test_rerank_stage_uses_query_from_retrieval_and_trims() -> None:
    retrieval = RetrievalResult(query="q", chunks=_chunks(5))
    stage = RerankStage(reranker=IdentityReranker())
    result = await stage.run(RerankInput(retrieval=retrieval, top_k=3), trace=TRACE)

    assert result.status is StageStatus.OK
    assert result.stage == "rerank"
    assert result.data is not None
    assert len(result.data.chunks) == 3
    assert result.data.chunks == retrieval.chunks[:3]


async def test_generate_stage_wraps_generator() -> None:
    retrieval = RetrievalResult(query="what is the map endpoint", chunks=_chunks(2))
    stage = GenerateStage(generator=FakeGenerator())
    result = await stage.run(GenerateInput(retrieval=retrieval), trace=TRACE)

    assert result.status is StageStatus.OK
    assert result.stage == "generate"
    assert result.data is not None
    assert result.data.answer == "answer to what is the map endpoint"
    assert len(result.data.sources) == 2


async def test_index_stage_builds_index_and_reports_stats(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "scrape.md").write_text("# Scrape\n\nHow to scrape pages with Firecrawl.\n")
    (docs / "map.md").write_text("# Map\n\nThe map endpoint lists site URLs.\n")
    index_path = tmp_path / "index.json"

    stage = IndexStage(api_key=None)
    inp = IndexInput(docs_dir=docs, index_path=index_path, no_embeddings=True, verbose=False)
    result = await stage.run(inp, trace=TRACE)

    assert result.status is StageStatus.OK
    assert result.stage == "index"
    assert isinstance(result.data, IndexingResult)
    assert result.data.files == 2
    assert result.data.chunks >= 2
    assert result.data.embedded is False
    assert index_path.exists()
    assert result.data.index_bytes == index_path.stat().st_size


async def test_index_stage_missing_docs_dir_is_declared_error(tmp_path: Path) -> None:
    stage = IndexStage(api_key=None)
    inp = IndexInput(
        docs_dir=tmp_path / "nope",
        index_path=tmp_path / "index.json",
        no_embeddings=True,
        verbose=False,
    )
    result = await stage.run(inp, trace=TRACE)

    assert result.status is StageStatus.ERROR
    assert result.data is None
    assert result.errors and "does not exist" in result.errors[0]


async def test_stage_envelope_carries_latency_metric() -> None:
    stage = SearchStage(retriever=FakeRetriever(_chunks(1)))
    result = await stage.run(SearchInput(query="q"), trace=TRACE)
    assert "latency_ms" in result.metrics


async def test_search_stage_rejects_invalid_input() -> None:
    stage = SearchStage(retriever=FakeRetriever(_chunks(1)))
    result = await stage.run({"query": "q", "top_k": "not-an-int"}, trace=TRACE)  # type: ignore[arg-type]
    assert result.status is StageStatus.ERROR
