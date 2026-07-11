from pathlib import Path

from agentic_rag.config import Settings


def test_settings_defaults() -> None:
    settings = Settings()

    assert settings.data_dir == Path("data")
    assert settings.hf_dataset_id == "MMDocIR/MMDocIR_Evaluation_Dataset"
    assert settings.chroma_path == Path("data/chroma")
    assert settings.default_max_steps == 8


def test_settings_honors_env_overrides(monkeypatch) -> None:
    monkeypatch.setenv("AGENTIC_RAG_DATA_DIR", "custom-data")
    monkeypatch.setenv("AGENTIC_RAG_HF_DATASET_ID", "custom/dataset")
    monkeypatch.setenv("AGENTIC_RAG_CHROMA_PATH", "custom-chroma")
    monkeypatch.setenv("AGENTIC_RAG_DEFAULT_MAX_STEPS", "13")

    settings = Settings()

    assert settings.data_dir == Path("custom-data")
    assert settings.hf_dataset_id == "custom/dataset"
    assert settings.chroma_path == Path("custom-chroma")
    assert settings.default_max_steps == 13
