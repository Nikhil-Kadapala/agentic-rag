from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    data_dir: Path = Path("data")
    hf_dataset_id: str = "MMDocIR/MMDocIR_Evaluation_Dataset"
    chroma_path: Path = Path("data/chroma")
    default_max_steps: int = 8

    # RAG pipeline settings
    docs_dir: Path = Path("docs/firecrawl")
    gemini_api_key: str | None = None
    embedding_model: str = "gemini-embedding-001"
    default_top_k: int = 5

    # Index layout: indexes/<corpus>/<store>/index.json, with a manifest.json
    # (build provenance) next to the artifact. An explicit index_path wins.
    index_root: Path = Path("indexes")
    corpus: str = "firecrawl"
    vector_store: str = "json"
    index_path: Path | None = None

    # Chunking guardrails: split sections above this token estimate with an
    # overlapping sliding window so they are not silently truncated at embed time.
    max_chunk_tokens: int = 1800
    chunk_overlap_ratio: float = 0.15

    # Blending / Fusion settings
    hybrid_fusion_method: str = "rrf"  # "rrf" | "score_fusion"
    hybrid_rrf_k: float = 60.0
    hybrid_score_fusion_alpha: float = 0.5

    # Reranking (post-retrieval): over-fetch `retrieve_k` candidates, then a
    # Reranker re-scores and trims to `default_top_k`. "identity" is the no-op
    # default (off, unchanged behavior); set "flashrank" for the local
    # cross-encoder. `retrieve_k` only takes effect when a real reranker runs.
    # NOTE: default deliberately held at identity — the reranker/mode call is
    # deferred until the larger golden eval set exists (12 queries is noise).
    reranker: str = "identity"
    rerank_model: str = "ms-marco-MiniLM-L-12-v2"
    retrieve_k: int = 20

    model_config = SettingsConfigDict(env_prefix="AGENTIC_RAG_")

    def resolved_index_path(self) -> Path:
        """Where the index artifact lives: explicit override or derived layout."""
        if self.index_path is not None:
            return self.index_path
        return self.index_root / self.corpus / self.vector_store / "index.json"
