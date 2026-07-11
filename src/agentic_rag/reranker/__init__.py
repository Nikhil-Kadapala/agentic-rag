"""The Reranker seam and its providers."""

from __future__ import annotations

import importlib
from typing import Any

from agentic_rag.reranker.base import IdentityReranker, Reranker

# name -> "module:ClassName". Providers are imported lazily so the identity
# path — and every non-rerank stage that imports make_reranker — never pays
# FlashRank's onnxruntime import cost. FlashRank's model download is deferred
# further still, to the first rerank() call.
_RERANKERS: dict[str, str] = {
    "identity": "agentic_rag.reranker.base:IdentityReranker",
    "flashrank": "agentic_rag.reranker.flashrank:FlashRankReranker",
}


def make_reranker(name: str, **cfg: Any) -> Reranker:
    """Construct a Reranker provider by name (e.g. ``"identity"``, ``"flashrank"``)."""
    try:
        target = _RERANKERS[name]
    except KeyError as exc:
        raise KeyError(
            f"Unknown reranker: {name!r} (known: {sorted(_RERANKERS)})"
        ) from exc
    module_name, cls_name = target.split(":")
    cls: type[Reranker] = getattr(importlib.import_module(module_name), cls_name)
    return cls(**cfg)


__all__ = [
    "IdentityReranker",
    "Reranker",
    "make_reranker",
]
