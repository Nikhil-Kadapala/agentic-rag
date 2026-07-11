"""Hybrid Search Retriever combining BM25 lexical search and Gemini dense embeddings.

Loads the pre-computed index, evaluates a query against both sparse (BM25)
and dense (embeddings) paths, and fuses results using Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import ClassVar

from rank_bm25 import BM25Okapi

from agentic_rag.config import Settings
from agentic_rag.core.types import DocChunk, RetrievalResult
from agentic_rag.embedder import Embedder, EmbeddingError, GeminiEmbedder
from agentic_rag.retriever.base import Retriever
from agentic_rag.vectorstore import JsonVectorStore, load_manifest, tokenize


def _cosine_similarity(vec_a: list[float], vec_b: list[float], norm_b: float) -> float:
    """Compute cosine similarity between two vectors, with pre-computed norm for B."""
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot_product / (norm_a * norm_b)


class HybridRetriever(Retriever):
    """Retriever implementing Hybrid Search (BM25 + Cosine similarity embeddings).

    Adapter of the Retriever seam (see retriever/base.py). Retrieval mode and
    fusion knobs are fixed at construction; callers only see
    retrieve(query, top_k). The query Embedder is injectable — it defaults to
    a GeminiEmbedder when an API key is available.
    """

    name: ClassVar[str] = "hybrid"

    _MODES = ("hybrid", "bm25", "dense")
    _FUSION_METHODS = ("rrf", "score_fusion")

    def __init__(
        self,
        index_path: Path,
        *,
        model: str = "gemini-embedding-001",
        api_key: str | None = None,
        embedder: Embedder | None = None,
        mode: str = "hybrid",
        fusion_method: str | None = None,
        rrf_k: float | None = None,
        score_fusion_alpha: float | None = None,
    ) -> None:
        self.index_path = index_path
        self.model = model
        self._api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

        # Query-embedding provider on the Embedder seam. Explicit injection
        # wins; otherwise default to Gemini when a key is present; else none
        # (dense/hybrid degrade to BM25).
        if embedder is not None:
            self._embedder: Embedder | None = embedder
        elif self._api_key:
            self._embedder = GeminiEmbedder(api_key=self._api_key, model=model)
        else:
            self._embedder = None

        if mode not in self._MODES:
            raise ValueError(f"Unknown retrieval mode: {mode!r} (expected one of {self._MODES})")
        if mode == "dense" and self._embedder is None:
            raise ValueError("No embedder available; dense vector retrieval is unavailable.")
        self.mode = mode

        settings = Settings()
        self.fusion_method = fusion_method or settings.hybrid_fusion_method
        if self.fusion_method not in self._FUSION_METHODS:
            raise ValueError(f"Unknown hybrid fusion method: {self.fusion_method}")
        self.rrf_k = rrf_k if rrf_k is not None else settings.hybrid_rrf_k
        self.score_fusion_alpha = score_fusion_alpha if score_fusion_alpha is not None else settings.hybrid_score_fusion_alpha

        if not index_path.exists():
            raise FileNotFoundError(
                f"Index file '{index_path}' not found. Please build the index first using:\n"
                "python -m agentic_rag index"
            )

        # Load pre-computed index through the VectorStore seam
        self.index = JsonVectorStore(index_path).load()

        # Validate query-time config against the index's build manifest.
        # Legacy manifest-less indexes skip validation and behave as before.
        self.manifest = load_manifest(index_path)
        if self.manifest is not None and self.mode in ("hybrid", "dense"):
            if self.manifest.embedder is None:
                if self.mode == "dense":
                    raise ValueError(
                        f"Index at '{index_path}' was built without real embeddings "
                        "(manifest: embedder=null); dense retrieval is unavailable. "
                        "Rebuild with: python -m agentic_rag index"
                    )
                # hybrid: the dummy-embedding warning below degrades to BM25 at query time
            elif self._embedder is not None and (
                self.manifest.embedder != self._embedder.name
                or self.manifest.embedding_model != self._embedder.model
            ):
                # Compare the query embedder's OWN identity (provider + model),
                # not the `model` kwarg — the two can drift when an embedder is
                # injected without updating `model=`, which would silently pass
                # a mismatched provider (e.g. querying an OpenAI-built index
                # with the default Gemini model string).
                msg = (
                    f"Query embedder '{self._embedder.name}' (model '{self._embedder.model}') "
                    f"does not match the index's build embedder '{self.manifest.embedder}' "
                    f"(model '{self.manifest.embedding_model}') recorded in the manifest at "
                    f"'{index_path.parent}'. Rebuild the index or query with the matching embedder."
                )
                if self.mode == "dense":
                    raise ValueError(msg)
                sys.stderr.write(f"⚠️  {msg} Falling back to BM25 for the dense path.\n")
                self._embedder = None


        # Precompute norms for cosine similarity speedup
        self.norms = [math.sqrt(sum(v * v for v in emb)) for emb in self.index.embeddings]

        self._has_dummy_embeddings = False
        if self.norms and all(norm == 0.0 for norm in self.norms):
            self._has_dummy_embeddings = True

        # Initialize BM25
        corpus_tokens = [entry.tokens for entry in self.index.entries]
        self.bm25 = BM25Okapi(corpus_tokens)

    def retrieve(self, query: str, *, top_k: int = 5) -> RetrievalResult:
        """Search the document index and return ranked chunks using hybrid search."""
        if not query.strip():
            return RetrievalResult(query=query, chunks=[])

        # Local copy: hybrid degrades to bm25 mid-retrieve when the dense
        # path is unavailable, without mutating the retriever.
        mode = self.mode

        tokens = tokenize(query)

        # 1. Sparse Path (BM25)
        bm25_scores = self.bm25.get_scores(tokens)
        bm25_ranked = sorted(
            range(len(self.index.entries)),
            key=lambda idx: bm25_scores[idx],
            reverse=True,
        )

        # 2. Dense Path (Embeddings)
        dense_ranked: list[int] = []
        similarities: list[float] = []
        if mode in ("hybrid", "dense"):
            if self._has_dummy_embeddings:
                sys.stderr.write(
                    "⚠️  Warning: The search index contains dummy zero embeddings.\n"
                    "   Dense and hybrid retrieval will be inaccurate. Please rebuild the index with:\n"
                    "   python -m agentic_rag index\n"
                )
            if self._embedder is None:
                # dense-without-embedder is rejected at construction, so this
                # can only be hybrid: degrade gracefully to BM25.
                mode = "bm25"
            else:
                query_vector: list[float] | None = None
                try:
                    query_vector = self._embedder.embed_query(query)
                except EmbeddingError as exc:
                    if mode == "dense":
                        raise exc
                    mode = "bm25"  # downgrade to BM25 on failure

                index_dim = len(self.index.embeddings[0]) if self.index.embeddings else 0
                dim_mismatch = (
                    query_vector is not None
                    and index_dim
                    and not self._has_dummy_embeddings
                    and len(query_vector) != index_dim
                )
                if dim_mismatch and mode in ("hybrid", "dense"):
                    # Definitive embedding-space mismatch: the query vector's
                    # dimensionality differs from the indexed vectors, so the
                    # query embedder differs from the one that built the index.
                    # cosine similarity would silently truncate via zip() into a
                    # meaningless score, so refuse the dense path outright. (The
                    # dummy-zero-embedding case is handled separately above.)
                    dim_msg = (
                        f"Query embedding dimensionality ({len(query_vector) if query_vector else 0}) "
                        f"does not match the index's ({index_dim}); the query embedder differs from "
                        "the one that built the index. Rebuild with: python -m agentic_rag index"
                    )
                    if mode == "dense":
                        raise ValueError(dim_msg)
                    sys.stderr.write(f"⚠️  {dim_msg} Falling back to BM25 for the dense path.\n")
                    mode = "bm25"
                elif query_vector and mode in ("hybrid", "dense"):
                    similarities = [
                        _cosine_similarity(query_vector, emb, norm)
                        for emb, norm in zip(self.index.embeddings, self.norms)
                    ]
                    dense_ranked = sorted(
                        range(len(self.index.entries)),
                        key=lambda idx: similarities[idx],
                        reverse=True,
                    )

        # 3. Blending and Ranking
        final_ranked_indices: list[int] = []
        scores: dict[int, float] = {}

        if mode == "bm25":
            final_ranked_indices = bm25_ranked
            scores = {idx: float(bm25_scores[idx]) for idx in bm25_ranked}
        elif mode == "dense":
            final_ranked_indices = dense_ranked
            scores = {idx: float(similarities[idx]) for idx in dense_ranked}
        else:
            method = self.fusion_method
            k = self.rrf_k
            alpha = self.score_fusion_alpha

            if method == "rrf":
                # Hybrid: Reciprocal Rank Fusion (RRF)
                rrf_scores = {}
                for rank, idx in enumerate(bm25_ranked, 1):
                    rrf_scores[idx] = 1.0 / (k + rank)
                for rank, idx in enumerate(dense_ranked, 1):
                    rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (1.0 / (k + rank))

                final_ranked_indices = sorted(rrf_scores.keys(), key=lambda idx: rrf_scores[idx], reverse=True)
                scores = {idx: float(rrf_scores[idx]) for idx in final_ranked_indices}
            elif method == "score_fusion":
                # Hybrid: Normalized Score Fusion (Convex Combination)
                # Normalize BM25 scores
                bm25_min = min(bm25_scores) if len(bm25_scores) > 0 else 0.0
                bm25_max = max(bm25_scores) if len(bm25_scores) > 0 else 0.0
                bm25_range = bm25_max - bm25_min
                bm25_norm = []
                for score in bm25_scores:
                    if bm25_range > 0:
                        bm25_norm.append((score - bm25_min) / bm25_range)
                    else:
                        bm25_norm.append(0.0)

                # Normalize similarities
                dense_min = min(similarities) if len(similarities) > 0 else 0.0
                dense_max = max(similarities) if len(similarities) > 0 else 0.0
                dense_range = dense_max - dense_min
                dense_norm = []
                for score in similarities:
                    if dense_range > 0:
                        dense_norm.append((score - dense_min) / dense_range)
                    else:
                        dense_norm.append(0.0)

                # Linear fusion: score = alpha * dense_norm + (1 - alpha) * bm25_norm
                fusion_scores = {}
                for idx in range(len(self.index.entries)):
                    fusion_scores[idx] = alpha * dense_norm[idx] + (1.0 - alpha) * bm25_norm[idx]

                final_ranked_indices = sorted(fusion_scores.keys(), key=lambda idx: fusion_scores[idx], reverse=True)
                scores = {idx: float(fusion_scores[idx]) for idx in final_ranked_indices}
            else:
                raise ValueError(f"Unknown hybrid fusion method: {method}")

        # 4. Convert top-K to DocChunks
        chunks: list[DocChunk] = []
        for idx in final_ranked_indices[:top_k]:
            entry = self.index.entries[idx]
            chunks.append(
                DocChunk(
                    source=entry.source,
                    line_start=entry.line_start,
                    line_end=entry.line_end,
                    text=entry.text,
                    score=scores[idx],
                )
            )

        return RetrievalResult(query=query, chunks=chunks)
