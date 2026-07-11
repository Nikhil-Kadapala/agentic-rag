"""Retrieve → Generate pipeline.

Orchestrates a retriever and generator in sequence to answer
questions grounded in the local documentation corpus.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from agentic_rag.core.types import GenerationResult, RetrievalResult
from agentic_rag.generator.base import Generator
from agentic_rag.reranker.base import Reranker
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
    """RAG pipeline: Retrieve → (Rerank) → Generate.

    The optional reranker inserts a re-scoring step between retrieval and
    generation. When present, the pipeline over-fetches ``retrieve_k``
    candidates and lets the reranker trim them down to ``top_k`` — a
    cross-encoder only earns its keep when it has more candidates to reorder
    than it returns.
    """

    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        reranker: Reranker | None = None,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.reranker = reranker

    def run(
        self, query: str, *, top_k: int = 5, retrieve_k: int | None = None
    ) -> PipelineResult:
        """Run the full retrieve → (rerank) → generate pipeline."""
        t0 = time.perf_counter()

        # Over-fetch only when a reranker will trim; otherwise retrieve top_k
        # directly (unchanged two-step behavior).
        fetch_k = retrieve_k if (self.reranker is not None and retrieve_k) else top_k

        # Step 1: Retrieve
        t_retrieve = time.perf_counter()
        retrieval = self.retriever.retrieve(query, top_k=fetch_k)
        retrieve_ms = (time.perf_counter() - t_retrieve) * 1000

        # Step 2: Rerank (optional)
        rerank_ms = 0.0
        if self.reranker is not None:
            t_rerank = time.perf_counter()
            retrieval = self.reranker.rerank(query, retrieval, top_k=top_k)
            rerank_ms = (time.perf_counter() - t_rerank) * 1000

        # Step 3: Generate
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

        metrics: dict[str, float] = {
            "retrieve_ms": round(retrieve_ms, 1),
            "generate_ms": round(generate_ms, 1),
            "total_ms": round(total_ms, 1),
            "chunks_retrieved": len(retrieval.chunks),
        }
        if self.reranker is not None:
            metrics["rerank_ms"] = round(rerank_ms, 1)
            metrics["chunks_fetched"] = float(fetch_k)

        return PipelineResult(
            answer=generation.answer,
            sources=sources,
            retrieval=retrieval,
            generation=generation,
            metrics=metrics,
        )
