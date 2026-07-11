"""FlashRank-backed Reranker: the local cross-encoder scoring provider.

Wraps FlashRank's ONNX cross-encoder (no torch). The model is loaded lazily on
the first :meth:`rerank` call, so constructing a ``FlashRankReranker`` costs
nothing and touches no disk or network until it actually scores — the same
lazy-client discipline the GeminiEmbedder uses. Being local and deterministic,
it re-runs the eval harness for free, which matters while the eval loop is
API-budget-gated.
"""

from __future__ import annotations

from typing import ClassVar

from flashrank import Ranker, RerankRequest

from agentic_rag.core.types import DocChunk, RetrievalResult
from agentic_rag.reranker.base import Reranker

# ~34MB pairwise cross-encoder — best ranking precision in the small-model tier.
DEFAULT_RERANK_MODEL = "ms-marco-MiniLM-L-12-v2"


class FlashRankReranker(Reranker):
    """Re-scores retrieved chunks against the query with a FlashRank cross-encoder.

    The query embedder ranks by dense/lexical similarity; this re-reads each
    chunk *jointly* with the query and produces a sharper relevance score, then
    keeps the top ``top_k``. The reranked score replaces ``DocChunk.score`` so
    downstream (generation, sources) sees the cross-encoder relevance.
    """

    name: ClassVar[str] = "flashrank"

    def __init__(
        self,
        *,
        model: str = DEFAULT_RERANK_MODEL,
        cache_dir: str | None = None,
        ranker: Ranker | None = None,
    ) -> None:
        self.model = model
        self._cache_dir = cache_dir
        # Injectable for tests; otherwise built lazily on first use so the model
        # download is deferred out of construction.
        self._ranker = ranker

    @property
    def ranker(self) -> Ranker:
        if self._ranker is None:
            kwargs = {"model_name": self.model}
            if self._cache_dir is not None:
                kwargs["cache_dir"] = self._cache_dir
            self._ranker = Ranker(**kwargs)
        return self._ranker

    def rerank(
        self, query: str, retrieval: RetrievalResult, *, top_k: int = 5
    ) -> RetrievalResult:
        if not retrieval.chunks:
            return RetrievalResult(query=retrieval.query, chunks=[])

        # Address chunks by list index so the ranked ids map straight back.
        passages = [
            {"id": i, "text": chunk.text} for i, chunk in enumerate(retrieval.chunks)
        ]
        ranked = self.ranker.rerank(RerankRequest(query=query, passages=passages))

        reranked: list[DocChunk] = []
        for item in ranked[:top_k]:
            chunk = retrieval.chunks[int(item["id"])]
            reranked.append(chunk.model_copy(update={"score": float(item["score"])}))
        return RetrievalResult(query=retrieval.query, chunks=reranked)
