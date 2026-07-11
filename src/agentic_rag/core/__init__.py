"""Core primitive contracts for agentic RAG."""

from agentic_rag.core.registry import StageRegistry, default_registry, stage
from agentic_rag.core.stage import Stage, StageError, StageResult, StageStatus, TraceContext
from agentic_rag.core.types import (
    Candidate,
    Chunk,
    DocChunk,
    GenerationResult,
    Granularity,
    IndexingResult,
    LayoutType,
    Query,
    RetrievalResult,
    TextSource,
)

__all__ = [
    "Candidate",
    "Chunk",
    "DocChunk",
    "GenerationResult",
    "Granularity",
    "IndexingResult",
    "LayoutType",
    "Query",
    "RetrievalResult",
    "Stage",
    "StageError",
    "StageRegistry",
    "StageResult",
    "StageStatus",
    "TextSource",
    "TraceContext",
    "default_registry",
    "stage",
]
