"""The Reranker seam and its providers."""

from __future__ import annotations

from typing import Any

from agentic_rag.reranker.base import IdentityReranker, Reranker

_RERANKERS: dict[str, type[Reranker]] = {
    IdentityReranker.name: IdentityReranker,
}


def make_reranker(name: str, **cfg: Any) -> Reranker:
    """Construct a Reranker provider by name (e.g. ``"identity"``)."""
    try:
        cls = _RERANKERS[name]
    except KeyError as exc:
        raise KeyError(f"Unknown reranker: {name!r} (known: {sorted(_RERANKERS)})") from exc
    return cls(**cfg)


__all__ = [
    "IdentityReranker",
    "Reranker",
    "make_reranker",
]
