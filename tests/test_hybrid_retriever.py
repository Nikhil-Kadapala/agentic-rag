"""Tests for the hybrid search retriever."""

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from agentic_rag.embedder import Embedder
from agentic_rag.retriever.hybrid_retriever import HybridRetriever, _cosine_similarity
from agentic_rag.vectorstore import IndexEntry, IndexManifest, SearchIndex, save_manifest


class _FakeEmbedder(Embedder):
    """Returns a fixed query vector — stands in for a real embedder.

    Defaults its identity to the Gemini index identity the test manifests use,
    so a plain fake reads as "the same embedder that built the index". Pass a
    different ``model`` (or use a subclass with a different ``name``) to
    simulate querying with a mismatched provider/model.
    """

    name = "gemini"

    def __init__(
        self, query_vector: list[float], *, model: str = "gemini-embedding-001"
    ) -> None:
        self._vec = query_vector
        self.model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [list(self._vec) for _ in texts]


class _OtherProviderEmbedder(_FakeEmbedder):
    """Same model string as the Gemini fake, but a different provider slug —
    proves the retriever validates on provider identity, not the model kwarg."""

    name = "openai"


def test_cosine_similarity() -> None:
    # Exact same vector -> 1.0
    vec = [1.0, 2.0, 3.0]
    norm = (1**2 + 2**2 + 3**2) ** 0.5
    assert abs(_cosine_similarity(vec, vec, norm) - 1.0) < 1e-9

    # Orthogonal vector -> 0.0
    assert _cosine_similarity([1.0, 0.0], [0.0, 1.0], 1.0) == 0.0

    # Negative vector -> -1.0
    assert abs(_cosine_similarity([1.0, -1.0], [-1.0, 1.0], 2.0**0.5) - (-1.0)) < 1e-9


@pytest.fixture
def mock_index_path(tmp_path: Path) -> Path:
    """Create a mock index file for testing retrieval logic.

    Note: We add a 3rd dummy document to make the corpus size N=3.
    Otherwise, BM25Okapi returns exactly 0.0 IDF (and thus 0.0 score)
    for any query term that appears in exactly half the documents (1/2).
    With N=3, a term appearing in 1 document has a positive IDF score.
    """
    index = SearchIndex(
            entries=[
                IndexEntry(
                    id="chunk_0",
                    source="scrape.md",
                    headers=["Scrape"],
                    text="How to scrape a web page using firecrawl-py client.",
                    line_start=1,
                    line_end=5,
                    tokens=["how", "to", "scrape", "web", "page", "using", "firecrawl-py", "client"],
                ),
                IndexEntry(
                    id="chunk_1",
                    source="map.md",
                    headers=["Map"],
                    text="Getting site map structure and urls linked on home.",
                    line_start=1,
                    line_end=5,
                    tokens=["getting", "site", "map", "structure", "urls", "linked", "home"],
                ),
                IndexEntry(
                    id="chunk_2",
                    source="dummy.md",
                    headers=["Dummy"],
                    text="Unrelated information dummy text.",
                    line_start=1,
                    line_end=2,
                    tokens=["unrelated", "information", "dummy", "text"],
                ),
            ],
            embeddings=[
                [0.1, 0.2, 0.3],  # scrape
                [0.9, 0.1, 0.0],  # map
                [0.0, 0.8, 0.2],  # dummy
            ],
    )
    file_path = tmp_path / "test_index.json"
    file_path.write_text(index.model_dump_json(), encoding="utf-8")
    return file_path


class TestHybridRetriever:
    def test_init_index_missing(self, tmp_path: Path) -> None:
        missing = tmp_path / "missing.json"
        with pytest.raises(FileNotFoundError) as exc_info:
            HybridRetriever(missing)
        assert "not found" in str(exc_info.value)

    def test_bm25_only_retrieval(self, mock_index_path: Path) -> None:
        retriever = HybridRetriever(mock_index_path, api_key="dummy", mode="bm25")

        # Querying "scrape" should rank chunk_0 first
        result = retriever.retrieve("scrape a page")
        assert len(result.chunks) == 3
        assert result.chunks[0].source == "scrape.md"
        assert result.chunks[0].score > 0.0

        # Querying "map structure" should rank chunk_1 first
        result = retriever.retrieve("map structure")
        assert len(result.chunks) == 3
        assert result.chunks[0].source == "map.md"

    def test_dense_only_retrieval(self, mock_index_path: Path) -> None:
        # Fake embedder returns a query vector close to chunk_1's [0.9, 0.1, 0.0]
        retriever = HybridRetriever(
            mock_index_path, embedder=_FakeEmbedder([0.85, 0.15, 0.0]), mode="dense"
        )
        result = retriever.retrieve("site map design")

        assert len(result.chunks) == 3
        assert result.chunks[0].source == "map.md"  # should be closest

    def test_hybrid_rrf_blending(self, mock_index_path: Path) -> None:
        # Query vector close to map [0.9, 0.1, 0.0]
        retriever = HybridRetriever(mock_index_path, embedder=_FakeEmbedder([0.8, 0.2, 0.0]))

        # If query is "scrape map structure":
        # BM25 tokens: ["scrape", "map", "structure"]
        # chunk_0 has "scrape" (1 token match)
        # chunk_1 has "map", "structure" (2 token matches) -> BM25 ranks chunk_1 first
        # Dense also ranks chunk_1 first.
        # Hybrid should rank chunk_1 first.
        result = retriever.retrieve("scrape map structure")
        assert result.chunks[0].source == "map.md"
        
        # Check that score contains RRF formula results:
        # rank 1 for both -> 1 / (60 + 1) + 1 / (60 + 1) = 2/61 = ~0.0327
        assert abs(result.chunks[0].score - (2.0 / 61.0)) < 1e-4

    def test_fallback_when_api_key_missing(self, mock_index_path: Path) -> None:
        # Instantiating with no API key and no environment variables
        with patch.dict(os.environ, {}, clear=True):
            retriever = HybridRetriever(mock_index_path, api_key=None, mode="hybrid")

            # Retrieving in hybrid mode should gracefully downgrade to bm25
            result = retriever.retrieve("scrape")
            assert len(result.chunks) == 3
            assert result.chunks[0].source == "scrape.md"

    def test_hybrid_rrf_k_override(self, mock_index_path: Path) -> None:
        # k=10 fixed at construction
        retriever = HybridRetriever(
            mock_index_path, embedder=_FakeEmbedder([0.8, 0.2, 0.0]), rrf_k=10.0
        )
        result = retriever.retrieve("scrape map structure")
        assert result.chunks[0].source == "map.md"
        # rank 1 for both -> 1 / (10 + 1) + 1 / (10 + 1) = 2/11 = ~0.1818
        assert abs(result.chunks[0].score - (2.0 / 11.0)) < 1e-4

    def test_hybrid_score_fusion(self, mock_index_path: Path) -> None:
        retriever = HybridRetriever(
            mock_index_path,
            embedder=_FakeEmbedder([0.8, 0.2, 0.0]),
            fusion_method="score_fusion",
            score_fusion_alpha=0.6,
        )
        result = retriever.retrieve("scrape map structure")

        # Chunks should be returned
        assert len(result.chunks) == 3
        # Check that score calculation logic worked without error and score values are valid (0.0 <= score <= 1.0)
        for chunk in result.chunks:
            assert 0.0 <= chunk.score <= 1.0


def _manifest(**overrides: object) -> IndexManifest:
    base: dict[str, object] = {
        "corpus": "docs",
        "store": "json",
        "chunker": "markdown",
        "max_chunk_tokens": 1800,
        "chunk_overlap_ratio": 0.15,
        "embedder": "gemini",
        "embedding_model": "gemini-embedding-001",
        "embedding_dims": 3,
        "files": 3,
        "chunks": 3,
        "built_at": "2026-07-11T00:00:00+00:00",
    }
    base.update(overrides)
    return IndexManifest.model_validate(base)


class TestManifestValidation:
    """The retriever validates its query-time config against manifest.json."""

    def test_legacy_index_without_manifest_still_loads(
        self, mock_index_path: Path
    ) -> None:
        retriever = HybridRetriever(mock_index_path, embedder=_FakeEmbedder([1.0, 0.0, 0.0]))
        assert retriever.manifest is None

    def test_matching_manifest_loads_clean(self, mock_index_path: Path) -> None:
        save_manifest(_manifest(), mock_index_path)
        retriever = HybridRetriever(
            mock_index_path, embedder=_FakeEmbedder([1.0, 0.0, 0.0]), mode="dense"
        )
        assert retriever.manifest is not None
        assert retriever.retrieve("map structure").chunks

    def test_dense_on_model_mismatch_raises(self, mock_index_path: Path) -> None:
        save_manifest(_manifest(embedding_model="some-other-model"), mock_index_path)
        with pytest.raises(ValueError, match="does not match the index's build embedder"):
            HybridRetriever(
                mock_index_path, embedder=_FakeEmbedder([1.0, 0.0, 0.0]), mode="dense"
            )

    def test_dense_on_provider_mismatch_raises(self, mock_index_path: Path) -> None:
        # Gemini-built index queried with a different provider whose model
        # string coincidentally matches. Caught because validation compares the
        # embedder's own identity, not the `model` kwarg (which defaults to the
        # Gemini model and would spuriously match). Regression for gap #1.
        save_manifest(_manifest(), mock_index_path)
        with pytest.raises(ValueError, match="does not match the index's build embedder"):
            HybridRetriever(
                mock_index_path,
                embedder=_OtherProviderEmbedder([1.0, 0.0, 0.0]),
                mode="dense",
            )

    def test_hybrid_on_model_mismatch_degrades_to_bm25(
        self, mock_index_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        save_manifest(_manifest(embedding_model="some-other-model"), mock_index_path)
        retriever = HybridRetriever(
            mock_index_path, embedder=_FakeEmbedder([1.0, 0.0, 0.0]), mode="hybrid"
        )
        assert "does not match" in capsys.readouterr().err

        # The dense path is dropped; retrieval still works via BM25.
        result = retriever.retrieve("scrape a page")
        assert result.chunks[0].source == "scrape.md"

    def test_dense_on_unembedded_index_raises(self, mock_index_path: Path) -> None:
        save_manifest(
            _manifest(embedder=None, embedding_model=None, embedding_dims=0),
            mock_index_path,
        )
        with pytest.raises(ValueError, match="without real embeddings"):
            HybridRetriever(
                mock_index_path, embedder=_FakeEmbedder([1.0, 0.0, 0.0]), mode="dense"
            )

    def test_bm25_mode_skips_manifest_checks(self, mock_index_path: Path) -> None:
        save_manifest(_manifest(embedding_model="some-other-model"), mock_index_path)
        retriever = HybridRetriever(mock_index_path, api_key="dummy", mode="bm25")
        assert retriever.retrieve("scrape a page").chunks


class TestDimensionGuard:
    """The retriever refuses a query vector whose dimensionality differs from
    the indexed vectors, instead of letting cosine similarity silently truncate
    via zip() into a meaningless score. Regression for gap #2."""

    def test_dense_on_dim_mismatch_raises(self, mock_index_path: Path) -> None:
        # Index vectors are 3-dim; a 4-dim query vector is a definitive
        # embedding-space mismatch. No manifest, so the load-time identity check
        # passes and this isolates the query-time dims guard.
        retriever = HybridRetriever(
            mock_index_path, embedder=_FakeEmbedder([1.0, 0.0, 0.0, 0.0]), mode="dense"
        )
        with pytest.raises(ValueError, match="dimensionality"):
            retriever.retrieve("map structure")

    def test_hybrid_on_dim_mismatch_degrades_to_bm25(
        self, mock_index_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        retriever = HybridRetriever(
            mock_index_path, embedder=_FakeEmbedder([1.0, 0.0, 0.0, 0.0]), mode="hybrid"
        )
        result = retriever.retrieve("scrape a page")
        assert "dimensionality" in capsys.readouterr().err
        # Dense path dropped; BM25 still ranks the lexical match first.
        assert result.chunks[0].source == "scrape.md"
