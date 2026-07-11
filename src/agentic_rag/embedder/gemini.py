"""Gemini-backed Embedder: the default dense embedding provider.

Wraps the Google GenAI ``embed_content`` API, batching inputs and validating
that every input gets exactly one non-empty vector back. The client is built
lazily so constructing a GeminiEmbedder (e.g. for a BM25-only retriever that
never embeds) costs nothing and touches no network.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar, cast

from google import genai
from google.genai import types as genai_types

from agentic_rag.embedder.base import Embedder, EmbeddingError

DEFAULT_EMBED_BATCH_SIZE = 50


class GeminiEmbedder(Embedder):
    """Embeds text via the Gemini embedding API."""

    name: ClassVar[str] = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-embedding-001",
        batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
    ) -> None:
        if not api_key:
            raise EmbeddingError("GeminiEmbedder requires an API key.")
        self.model = model
        self.batch_size = batch_size
        self._api_key = api_key
        self._client: genai.Client | None = None

    @property
    def client(self) -> genai.Client:
        if self._client is None:
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def embed(
        self,
        texts: list[str],
        *,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        """Embed ``texts`` in batches. ``progress_callback(done, total)`` fires
        before each batch is sent."""
        embeddings: list[list[float]] = []
        total = len(texts)

        for start in range(0, total, self.batch_size):
            batch = texts[start : start + self.batch_size]
            if progress_callback is not None:
                progress_callback(start, total)

            try:
                response = self.client.models.embed_content(
                    model=self.model,
                    # list[str] is valid at runtime; mypy rejects it only
                    # because list is invariant in its element type
                    contents=cast(genai_types.ContentListUnion, batch),
                )
            except Exception as exc:  # noqa: BLE001 — surface any backend error uniformly
                raise EmbeddingError(
                    f"Embedding API call failed at batch offset {start}: {exc}"
                ) from exc

            batch_embeddings = response.embeddings or []
            if len(batch_embeddings) != len(batch):
                raise EmbeddingError(
                    f"Embedding API returned {len(batch_embeddings)} embeddings "
                    f"for {len(batch)} inputs at batch offset {start}."
                )
            for emb in batch_embeddings:
                if emb.values is None:
                    raise EmbeddingError(
                        f"Embedding API returned an empty embedding at batch offset {start}."
                    )
                embeddings.append(emb.values)

        if progress_callback is not None:
            progress_callback(total, total)

        return embeddings
