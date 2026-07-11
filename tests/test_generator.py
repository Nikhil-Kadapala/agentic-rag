"""Tests for the Generator seam and provider selection."""

import pytest

from agentic_rag.generator import Generator, LlmGenerator, make_generator


def test_llm_generator_implements_generator() -> None:
    assert issubclass(LlmGenerator, Generator)


def test_make_generator_returns_llm_generator() -> None:
    gen = make_generator("gemini", api_key="dummy")
    assert isinstance(gen, Generator)
    assert gen.name == "gemini"


def test_make_generator_unknown_raises() -> None:
    with pytest.raises(KeyError):
        make_generator("openai")
