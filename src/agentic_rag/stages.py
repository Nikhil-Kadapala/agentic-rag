"""Stage wrappers for the per-stage CLI.

Each class adapts one seam (index build, Retriever, Reranker, Generator) to
the async Stage contract so the CLI can emit one uniform StageResult JSON
envelope per invocation. Adapters are fixed at construction; the pydantic
input model is what travels over the CLI boundary. Registration goes through
the ``@stage`` decorator, so the default StageRegistry is the CLI's lookup
table for stage names.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from agentic_rag.core.registry import stage
from agentic_rag.core.stage import Stage, StageError
from agentic_rag.core.types import GenerationResult, IndexingResult, RetrievalResult
from agentic_rag.generator.base import Generator
from agentic_rag.reranker.base import Reranker
from agentic_rag.retriever.base import Retriever
from agentic_rag.chunker import DEFAULT_CHUNK_OVERLAP_RATIO, DEFAULT_MAX_CHUNK_TOKENS
from agentic_rag.indexer import IndexBuildError, build_index


class IndexInput(BaseModel):
    docs_dir: Path
    index_path: Path
    model: str = "gemini-embedding-001"
    no_embeddings: bool = False
    max_chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKENS
    chunk_overlap_ratio: float = DEFAULT_CHUNK_OVERLAP_RATIO
    verbose: bool = True


@stage("index")
class IndexStage(Stage[IndexInput, IndexingResult]):
    """Chunk + embed + persist the search index (the offline setup stage)."""

    input_model = IndexInput
    output_model = IndexingResult

    def __init__(self, *, api_key: str | None = None) -> None:
        self._api_key = api_key

    async def _run(self, inp: IndexInput) -> IndexingResult:
        try:
            return build_index(
                inp.docs_dir,
                inp.index_path,
                model=inp.model,
                api_key=self._api_key,
                no_embeddings=inp.no_embeddings,
                max_chunk_tokens=inp.max_chunk_tokens,
                chunk_overlap_ratio=inp.chunk_overlap_ratio,
                verbose=inp.verbose,
            )
        except IndexBuildError as exc:
            raise StageError(str(exc)) from exc


class SearchInput(BaseModel):
    query: str
    top_k: int = 5


@stage("search")
class SearchStage(Stage[SearchInput, RetrievalResult]):
    """Run the configured Retriever over the persisted index."""

    input_model = SearchInput
    output_model = RetrievalResult

    def __init__(self, *, retriever: Retriever) -> None:
        self._retriever = retriever

    async def _run(self, inp: SearchInput) -> RetrievalResult:
        return self._retriever.retrieve(inp.query, top_k=inp.top_k)


class RerankInput(BaseModel):
    retrieval: RetrievalResult
    top_k: int = 5


@stage("rerank")
class RerankStage(Stage[RerankInput, RetrievalResult]):
    """Re-order retrieved chunks; the query rides inside the RetrievalResult."""

    input_model = RerankInput
    output_model = RetrievalResult

    def __init__(self, *, reranker: Reranker) -> None:
        self._reranker = reranker

    async def _run(self, inp: RerankInput) -> RetrievalResult:
        return self._reranker.rerank(inp.retrieval.query, inp.retrieval, top_k=inp.top_k)


class GenerateInput(BaseModel):
    retrieval: RetrievalResult


@stage("generate")
class GenerateStage(Stage[GenerateInput, GenerationResult]):
    """Produce a grounded answer from retrieved context."""

    input_model = GenerateInput
    output_model = GenerationResult

    def __init__(self, *, generator: Generator) -> None:
        self._generator = generator

    async def _run(self, inp: GenerateInput) -> GenerationResult:
        return self._generator.generate(inp.retrieval.query, inp.retrieval)
