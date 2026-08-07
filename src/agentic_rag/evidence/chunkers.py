"""Evidence-track chunkers: fixed line windows and whole-document controls."""

from __future__ import annotations

from typing import ClassVar

from agentic_rag.chunker.base import Chunker, RawChunk
from agentic_rag.chunker.markdown import MarkdownChunker, chunk_markdown


class FixedLineChunker(Chunker):
    """Naive fixed line-range chunking (historical baseline).

    Splits a file into windows of ``window_lines`` with ``overlap_lines`` overlap.
    Headers are left empty — this deliberately does not preserve structure.
    """

    name: ClassVar[str] = "fixed_lines"

    def __init__(self, *, window_lines: int = 100, overlap_lines: int = 20) -> None:
        if window_lines < 1:
            raise ValueError("window_lines must be >= 1")
        if overlap_lines < 0 or overlap_lines >= window_lines:
            raise ValueError("overlap_lines must be in [0, window_lines)")
        self.window_lines = window_lines
        self.overlap_lines = overlap_lines

    def chunk(self, content: str, source: str) -> list[RawChunk]:
        lines = content.splitlines()
        if not lines:
            return []
        chunks: list[RawChunk] = []
        step = self.window_lines - self.overlap_lines
        start = 0
        while start < len(lines):
            end = min(start + self.window_lines, len(lines))
            chunks.append(
                RawChunk(
                    source=source,
                    headers=[],
                    lines=lines[start:end],
                    line_start=start + 1,
                    line_end=end,
                )
            )
            if end >= len(lines):
                break
            start += step
        return chunks


class DocumentChunker(Chunker):
    """No-chunking control: one chunk per document.

    Used to reproduce the 07/24 claim that embedding whole documents can
    approach section-chunked retrieval for some workloads. Oversized docs are
    still emitted as a single chunk; the embedder may truncate.
    """

    name: ClassVar[str] = "document"

    def chunk(self, content: str, source: str) -> list[RawChunk]:
        lines = content.splitlines()
        if not lines:
            return []
        return [
            RawChunk(
                source=source,
                headers=[],
                lines=lines,
                line_start=1,
                line_end=len(lines),
            )
        ]


class HeaderAwareNoSplitChunker(Chunker):
    """Header-aware markdown chunking without oversized-section splitting."""

    name: ClassVar[str] = "header_aware"

    def chunk(self, content: str, source: str) -> list[RawChunk]:
        # Huge token budget so the sliding-window splitter never fires.
        return chunk_markdown(content, source, max_tokens=10**9, overlap_ratio=0.0)


class HeaderAwareSplitChunker(MarkdownChunker):
    """Production default: header-aware + oversized overlapping splits."""

    name: ClassVar[str] = "header_aware_split"


EVIDENCE_CHUNKERS: dict[str, type[Chunker]] = {
    FixedLineChunker.name: FixedLineChunker,
    DocumentChunker.name: DocumentChunker,
    HeaderAwareNoSplitChunker.name: HeaderAwareNoSplitChunker,
    HeaderAwareSplitChunker.name: HeaderAwareSplitChunker,
}


def make_evidence_chunker(name: str, **cfg: object) -> Chunker:
    try:
        cls = EVIDENCE_CHUNKERS[name]
    except KeyError as exc:
        known = sorted(EVIDENCE_CHUNKERS)
        raise KeyError(f"Unknown evidence chunker: {name!r} (known: {known})") from exc
    return cls(**cfg)  # type: ignore[arg-type]
