"""Retrieve → Generate pipeline.

Orchestrates a retriever and generator in sequence to answer
questions grounded in the local documentation corpus.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from agentic_rag.core.types import GenerationResult, RetrievalResult
from agentic_rag.generator.base import Generator
from agentic_rag.retriever.base import Retriever


@dataclass
class PipelineResult:
    """Full result of a pipeline run including metrics."""

    answer: str
    sources: list[dict[str, str | int | float]]
    retrieval: RetrievalResult
    generation: GenerationResult
    metrics: dict[str, float] = field(default_factory=dict)


class Pipeline:
    """Simple two-step RAG pipeline: Retrieve → Generate."""

    def __init__(self, retriever: Retriever, generator: Generator) -> None:
        self.retriever = retriever
        self.generator = generator

    def run(self, query: str, *, top_k: int = 5) -> PipelineResult:
        """Run the full retrieve → generate pipeline."""
        t0 = time.perf_counter()

        # Step 1: Retrieve
        t_retrieve = time.perf_counter()
        retrieval = self.retriever.retrieve(query, top_k=top_k)
        retrieve_ms = (time.perf_counter() - t_retrieve) * 1000

        # Step 2: Generate
        t_generate = time.perf_counter()
        generation = self.generator.generate(query, retrieval)
        generate_ms = (time.perf_counter() - t_generate) * 1000

        total_ms = (time.perf_counter() - t0) * 1000

        # Build source summaries
        sources: list[dict[str, str | int | float]] = [
            {
                "file": chunk.source,
                "lines": f"{chunk.line_start}-{chunk.line_end}",
                "score": round(chunk.score, 2),
            }
            for chunk in retrieval.chunks
        ]

        return PipelineResult(
            answer=generation.answer,
            sources=sources,
            retrieval=retrieval,
            generation=generation,
            metrics={
                "retrieve_ms": round(retrieve_ms, 1),
                "generate_ms": round(generate_ms, 1),
                "total_ms": round(total_ms, 1),
                "chunks_retrieved": len(retrieval.chunks),
            },
        )
