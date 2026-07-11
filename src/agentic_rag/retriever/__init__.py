"""The Retriever seam and its adapters (query-time only).

Index building lives in :mod:`agentic_rag.indexer`; chunking in
:mod:`agentic_rag.chunker`. A retriever orchestrates retrieval — sparse,
dense, fusion — per its constructed config, delegating query embedding to the
Embedder seam and index loading to the VectorStore seam.
"""

from agentic_rag.retriever.base import Retriever
from agentic_rag.retriever.grep_retriever import GrepRetriever
from agentic_rag.retriever.hybrid_retriever import HybridRetriever

__all__ = [
    "GrepRetriever",
    "HybridRetriever",
    "Retriever",
]
