"""The Generator seam and its providers."""

from __future__ import annotations

from typing import Any

from agentic_rag.generator.base import Generator
from agentic_rag.generator.llm_generator import LlmGenerator

_GENERATORS: dict[str, type[Generator]] = {
    LlmGenerator.name: LlmGenerator,
}


def make_generator(name: str, **cfg: Any) -> Generator:
    """Construct a Generator provider by name (e.g. ``"gemini"``)."""
    try:
        cls = _GENERATORS[name]
    except KeyError as exc:
        raise KeyError(f"Unknown generator: {name!r} (known: {sorted(_GENERATORS)})") from exc
    return cls(**cfg)


__all__ = [
    "Generator",
    "LlmGenerator",
    "make_generator",
]
