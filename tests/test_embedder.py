"""Tests for the Embedder seam and the Gemini provider."""

from unittest.mock import MagicMock, patch

import pytest

from agentic_rag.embedder import Embedder, EmbeddingError, GeminiEmbedder, make_embedder


class _CountingEmbedder(Embedder):
    name = "counting"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(t))] for t in texts]


def test_embed_query_defaults_to_single_batch() -> None:
    assert _CountingEmbedder().embed_query("abc") == [3.0]


def test_make_embedder_returns_gemini() -> None:
    emb = make_embedder("gemini", api_key="k")
    assert isinstance(emb, GeminiEmbedder)
    assert emb.name == "gemini"


def test_make_embedder_unknown_raises() -> None:
    with pytest.raises(KeyError):
        make_embedder("cohere")


def test_gemini_embedder_requires_api_key() -> None:
    with pytest.raises(EmbeddingError):
        GeminiEmbedder(api_key="")


def _fake_response(vectors: list[list[float]]) -> MagicMock:
    resp = MagicMock()
    resp.embeddings = [MagicMock(values=v) for v in vectors]
    return resp


@patch("agentic_rag.embedder.gemini.genai.Client")
def test_gemini_embedder_batches_and_reports_progress(mock_client_cls: MagicMock) -> None:
    mock_client = MagicMock()
    mock_client_cls.return_value = mock_client
    # batch_size=2 over 3 inputs -> two API calls: [a, b], [c]
    mock_client.models.embed_content.side_effect = [
        _fake_response([[1.0], [2.0]]),
        _fake_response([[3.0]]),
    ]

    emb = GeminiEmbedder(api_key="k", batch_size=2)
    progress: list[tuple[int, int]] = []
    out = emb.embed(["a", "b", "c"], progress_callback=lambda d, t: progress.append((d, t)))

    assert out == [[1.0], [2.0], [3.0]]
    assert mock_client.models.embed_content.call_count == 2
    assert progress[0] == (0, 3)
    assert progress[-1] == (3, 3)


@patch("agentic_rag.embedder.gemini.genai.Client")
def test_gemini_embedder_count_mismatch_raises(mock_client_cls: MagicMock) -> None:
    mock_client = MagicMock()
    mock_client_cls.return_value = mock_client
    mock_client.models.embed_content.return_value = _fake_response([[1.0]])  # 1 for 2 inputs

    with pytest.raises(EmbeddingError):
        GeminiEmbedder(api_key="k").embed(["a", "b"])


@patch("agentic_rag.embedder.gemini.genai.Client")
def test_gemini_embedder_empty_vector_raises(mock_client_cls: MagicMock) -> None:
    mock_client = MagicMock()
    mock_client_cls.return_value = mock_client
    bad = MagicMock()
    bad.embeddings = [MagicMock(values=None)]
    mock_client.models.embed_content.return_value = bad

    with pytest.raises(EmbeddingError):
        GeminiEmbedder(api_key="k").embed(["a"])


@patch("agentic_rag.embedder.gemini.genai.Client")
def test_gemini_embedder_wraps_api_failure(mock_client_cls: MagicMock) -> None:
    mock_client = MagicMock()
    mock_client_cls.return_value = mock_client
    mock_client.models.embed_content.side_effect = RuntimeError("boom")

    with pytest.raises(EmbeddingError):
        GeminiEmbedder(api_key="k").embed(["a"])


@patch("agentic_rag.embedder.gemini.genai.Client")
def test_gemini_client_is_lazy(mock_client_cls: MagicMock) -> None:
    # Constructing the embedder must not build a client (BM25-only retrievers
    # construct a GeminiEmbedder they may never use).
    GeminiEmbedder(api_key="k")
    mock_client_cls.assert_not_called()
