"""Markdown-aware chunker: the default Chunker provider.

Splits markdown files into coherent semantic sections based on header boundaries
(#, ##, ###) while preserving parent header context and line numbers.

Oversized sections that would exceed the embedding model's token limit are
split with an overlapping sliding window so no chunk is silently truncated at
embed time. Sub-chunks inherit the parent section's header breadcrumb.
"""

from __future__ import annotations

import re
from typing import ClassVar

from agentic_rag.chunker.base import (
    DEFAULT_CHUNK_OVERLAP_RATIO,
    DEFAULT_MAX_CHUNK_TOKENS,
    Chunker,
    RawChunk,
    estimate_tokens,
)


def _get_header_level(line: str) -> int | None:
    """Return the heading level (1-6) if the line is a header, else None."""
    match = re.match(r"^(#{1,6})\s+(.+)$", line)
    if match:
        return len(match.group(1))
    return None


def _clean_header_text(line: str) -> str:
    """Extract clean header text from a header line."""
    match = re.match(r"^#{1,6}\s+(.+)$", line)
    if match:
        return match.group(1).strip()
    return line.strip()


def is_pure_header_chunk(chunk: RawChunk) -> bool:
    """Return True if the chunk contains only header lines and empty lines."""
    for line in chunk.lines:
        line_stripped = line.strip()
        if not line_stripped:
            continue
        if _get_header_level(line_stripped) is None:
            return False
    return True


def _word_split_line(line: str, abs_line_no: int, max_tokens: int) -> list[tuple[str, int]]:
    """Word-split a single physical line whose token estimate exceeds max_tokens.

    All pieces share abs_line_no as their line number so citations still point
    at the correct source line. Used only as a fallback for pathological single
    lines (e.g. a very long unwrapped paragraph or code line).
    """
    words = line.split()
    if not words:
        return [(line, abs_line_no)]

    pieces: list[tuple[str, int]] = []
    current: list[str] = []
    for word in words:
        current.append(word)
        if estimate_tokens(" ".join(current)) > max_tokens and len(current) > 1:
            current.pop()
            pieces.append((" ".join(current), abs_line_no))
            current = [word]
    if current:
        pieces.append((" ".join(current), abs_line_no))
    return pieces


def _split_oversized_chunk(
    chunk: RawChunk, max_tokens: int, overlap_ratio: float
) -> list[RawChunk]:
    """Sliding-window split a chunk that exceeds max_tokens into sub-chunks.

    Sub-chunks inherit the parent header breadcrumb and keep exact line ranges.
    Consecutive windows overlap by ~overlap_ratio of the window so answers that
    straddle a window boundary are not lost.
    """
    if estimate_tokens("\n".join(chunk.lines)) <= max_tokens:
        return [chunk]

    # Explode into (text, absolute_line_number) units, further splitting any
    # single line that alone blows the budget so every unit is embeddable.
    units: list[tuple[str, int]] = []
    for offset, line in enumerate(chunk.lines):
        abs_no = chunk.line_start + offset
        if estimate_tokens(line) > max_tokens:
            units.extend(_word_split_line(line, abs_no, max_tokens))
        else:
            units.append((line, abs_no))

    sub_chunks: list[RawChunk] = []
    n = len(units)
    start = 0
    while start < n:
        end = start
        tokens = 0
        while end < n:
            unit_tokens = estimate_tokens(units[end][0])
            if tokens + unit_tokens > max_tokens and end > start:
                break
            tokens += unit_tokens
            end += 1

        window = units[start:end]
        sub_chunks.append(
            RawChunk(
                source=chunk.source,
                headers=list(chunk.headers),
                lines=[text for text, _ in window],
                line_start=window[0][1],
                line_end=window[-1][1],
            )
        )

        if end >= n:
            break

        span = end - start
        overlap = int(span * overlap_ratio)
        if overlap_ratio > 0 and overlap == 0 and span > 1:
            overlap = 1  # keep a real overlap even for small windows
        next_start = end - overlap
        if next_start <= start:  # guarantee forward progress
            next_start = start + 1
        start = next_start

    return sub_chunks


def chunk_markdown(
    content: str,
    source_rel_path: str,
    *,
    max_tokens: int = DEFAULT_MAX_CHUNK_TOKENS,
    overlap_ratio: float = DEFAULT_CHUNK_OVERLAP_RATIO,
) -> list[RawChunk]:
    """Split markdown content into raw chunks by heading boundaries.

    Sections larger than max_tokens are further split with an overlapping
    sliding window (overlap_ratio of the window) to avoid embed-time truncation.
    """
    lines = content.splitlines()
    raw_chunks: list[RawChunk] = []

    current_headers: list[str] = []
    current_chunk_lines: list[str] = []
    chunk_start_line = 1

    for idx, line in enumerate(lines, 1):
        level = _get_header_level(line)
        if level is not None:
            # We found a header. Save the previous chunk if it has content.
            if current_chunk_lines:
                raw_chunks.append(
                    RawChunk(
                        source=source_rel_path,
                        headers=list(current_headers),
                        lines=current_chunk_lines,
                        line_start=chunk_start_line,
                        line_end=idx - 1,
                    )
                )
                current_chunk_lines = []

            # Update heading context hierarchy
            clean_text = _clean_header_text(line)
            current_headers = current_headers[: level - 1]
            while len(current_headers) < level - 1:
                current_headers.append("")  # Fill missing parent levels if any
            current_headers.append(clean_text)
            chunk_start_line = idx

        current_chunk_lines.append(line)

    # Save the final chunk
    if current_chunk_lines:
        raw_chunks.append(
            RawChunk(
                source=source_rel_path,
                headers=list(current_headers),
                lines=current_chunk_lines,
                line_start=chunk_start_line,
                line_end=len(lines),
            )
        )

    # Post-process: merge pure header chunks forward
    merged_chunks: list[RawChunk] = []
    for chunk in raw_chunks:
        chunk_text = "\n".join(chunk.lines).strip()
        if not chunk_text:
            continue

        if not merged_chunks:
            merged_chunks.append(chunk)
            continue

        prev = merged_chunks[-1]
        if is_pure_header_chunk(prev):
            # Prepend lines to the current chunk and update start line
            chunk.lines = prev.lines + chunk.lines
            chunk.line_start = prev.line_start
            merged_chunks[-1] = chunk
        else:
            merged_chunks.append(chunk)

    # Post-process: split any oversized section into overlapping sub-chunks
    final_chunks: list[RawChunk] = []
    for chunk in merged_chunks:
        final_chunks.extend(_split_oversized_chunk(chunk, max_tokens, overlap_ratio))

    return final_chunks


class MarkdownChunker(Chunker):
    """Header-boundary chunking for markdown, with oversized-section splitting.

    Adapter of the Chunker seam (see chunker/base.py). Token budget and overlap
    are fixed at construction; callers only see ``chunk(content, source)``.
    """

    name: ClassVar[str] = "markdown"

    def __init__(
        self,
        *,
        max_tokens: int = DEFAULT_MAX_CHUNK_TOKENS,
        overlap_ratio: float = DEFAULT_CHUNK_OVERLAP_RATIO,
    ) -> None:
        self.max_tokens = max_tokens
        self.overlap_ratio = overlap_ratio

    def chunk(self, content: str, source: str) -> list[RawChunk]:
        return chunk_markdown(
            content,
            source,
            max_tokens=self.max_tokens,
            overlap_ratio=self.overlap_ratio,
        )
