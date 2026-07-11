"""Offline index builder: the orchestration behind the ``index`` stage.

Walks a docs tree and drives the three build-time seams in sequence —
Chunker → Embedder → VectorStore — then records build provenance in a
``manifest.json`` next to the index artifact so the retriever can validate
its query-time config at load.

Progress logging goes to stderr so callers (the ``index`` stage CLI) can keep
stdout clean for the StageResult JSON envelope.
"""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from agentic_rag.chunker import (
    DEFAULT_CHUNK_OVERLAP_RATIO,
    DEFAULT_MAX_CHUNK_TOKENS,
    Chunker,
    MarkdownChunker,
    estimate_tokens,
    format_chunk_text,
)
from agentic_rag.core.types import IndexingResult
from agentic_rag.embedder import EmbeddingError, GeminiEmbedder
from agentic_rag.vectorstore import (
    IndexEntry,
    IndexManifest,
    JsonVectorStore,
    SearchIndex,
    VectorStore,
    save_manifest,
    tokenize,
)

__all__ = ["IndexBuildError", "build_index"]


class IndexBuildError(Exception):
    """Declared index-build failure: missing docs, nothing to index, embed error."""


def _log(msg: str) -> None:
    print(msg, file=sys.stderr)


def build_index(
    docs_dir: Path,
    index_path: Path,
    *,
    model: str = "gemini-embedding-001",
    api_key: str | None = None,
    no_embeddings: bool = False,
    max_chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKENS,
    chunk_overlap_ratio: float = DEFAULT_CHUNK_OVERLAP_RATIO,
    chunker: Chunker | None = None,
    store: VectorStore | None = None,
    verbose: bool = True,
) -> IndexingResult:
    """Build and save the hybrid search index (+ manifest), returning build stats.

    ``chunker`` and ``store`` are injectable seams; they default to
    :class:`MarkdownChunker` (with the given budgets) and a
    :class:`JsonVectorStore` at ``index_path``.
    """
    if chunker is None:
        chunker = MarkdownChunker(max_tokens=max_chunk_tokens, overlap_ratio=chunk_overlap_ratio)
    if store is None:
        store = JsonVectorStore(index_path)

    if verbose:
        _log(f"📂 Scanning docs in: {docs_dir}")

    if not docs_dir.is_dir():
        raise IndexBuildError(f"docs directory '{docs_dir}' does not exist")

    # 1. Walk and chunk all markdown files through the Chunker seam
    all_chunks = []
    md_files = list(docs_dir.glob("**/*.md"))
    for md_file in sorted(md_files):
        try:
            content = md_file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            if verbose:
                _log(f"⚠️  Skipping readable failure on {md_file}: {exc}")
            continue

        rel_path = str(md_file.relative_to(docs_dir))
        all_chunks.extend(chunker.chunk(content, rel_path))

    if not all_chunks:
        raise IndexBuildError(f"no markdown chunks found to index under '{docs_dir}'")

    over_limit = sum(
        1 for c in all_chunks if estimate_tokens(format_chunk_text(c)) > max_chunk_tokens
    )
    if verbose:
        _log(f"🧩 Created {len(all_chunks)} semantic chunks from {len(md_files)} markdown files.")
        if over_limit:
            _log(
                f"⚠️  {over_limit} chunk(s) still exceed {max_chunk_tokens} tokens "
                "after splitting (single oversized lines)."
            )

    # 2. Build index entries (formatting texts + tokenizing)
    entries: list[IndexEntry] = []
    texts_to_embed: list[str] = []

    for i, chunk in enumerate(all_chunks):
        formatted_text = format_chunk_text(chunk)
        entry = IndexEntry(
            id=f"chunk_{i}",
            source=chunk.source,
            headers=chunk.headers,
            text=formatted_text,
            line_start=chunk.line_start,
            line_end=chunk.line_end,
            tokens=tokenize(formatted_text),
            token_estimate=estimate_tokens(formatted_text),
        )
        entries.append(entry)
        texts_to_embed.append(formatted_text)

    # 3. Embed chunks via the Embedder seam
    api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    embeddings: list[list[float]] = []
    embedder_name: str | None = None

    if no_embeddings or not api_key:
        if verbose:
            _log("⚠️  No API key found or --no-embeddings set. Generating dummy zero embeddings.")
            _log("   Dense semantic search will be disabled, but lexical BM25 search will work.")
        # Populate dummy 3-dimensional zero embeddings
        embeddings = [[0.0, 0.0, 0.0] for _ in range(len(texts_to_embed))]
    else:
        if verbose:
            _log(f"🧠 Generating embeddings using model '{model}'...")
        embedder = GeminiEmbedder(api_key=api_key, model=model)
        embedder_name = embedder.name

        def _progress(done: int, total: int) -> None:
            if verbose:
                sys.stderr.write(f"\r   Progress: {done}/{total} chunks embedded...")
                sys.stderr.flush()

        try:
            embeddings = embedder.embed(texts_to_embed, progress_callback=_progress)
        except EmbeddingError as exc:
            raise IndexBuildError(str(exc)) from exc

        if verbose:
            _log(" Done!")

    embedded = embedder_name is not None

    # 4. Save index through the VectorStore seam, plus its build manifest
    index_data = SearchIndex(entries=entries, embeddings=embeddings)
    store.save(index_data)

    manifest = IndexManifest(
        corpus=str(docs_dir),
        store=store.name,
        chunker=chunker.name,
        max_chunk_tokens=max_chunk_tokens,
        chunk_overlap_ratio=chunk_overlap_ratio,
        embedder=embedder_name,
        embedding_model=model if embedded else None,
        embedding_dims=len(embeddings[0]) if embedded and embeddings else 0,
        files=len(md_files),
        chunks=len(entries),
        built_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    save_manifest(manifest, index_path)

    if verbose:
        _log(f"💾 Index saved successfully to: {index_path} ({index_path.stat().st_size / 1024:.1f} KB)")

    return IndexingResult(
        docs_dir=str(docs_dir),
        index_path=str(index_path),
        files=len(md_files),
        chunks=len(entries),
        oversized_chunks=over_limit,
        embedded=embedded,
        index_bytes=index_path.stat().st_size,
    )
