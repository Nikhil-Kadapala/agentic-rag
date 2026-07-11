"""The offline indexer: Chunker → Embedder → VectorStore orchestration."""

from agentic_rag.indexer.build import IndexBuildError, build_index

__all__ = [
    "IndexBuildError",
    "build_index",
]
