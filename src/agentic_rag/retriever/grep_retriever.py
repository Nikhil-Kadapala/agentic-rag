"""Grep-based document retriever.

Tokenizes the query into keywords, uses system grep to find matching files
in the docs corpus, scores by keyword-hit count, and extracts surrounding
context lines to build DocChunks.
"""

from __future__ import annotations

import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import ClassVar

from agentic_rag.core.types import DocChunk, RetrievalResult
from agentic_rag.retriever.base import Retriever

# Words too common to be useful as search terms.
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "so",
        "that",
        "the",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "which",
        "who",
        "will",
        "with",
        "you",
    }
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def tokenize_query(query: str) -> list[str]:
    """Extract search-worthy keywords from a natural-language query."""
    words = re.findall(r"[a-z0-9_\-./]+", query.lower())
    return [w for w in words if w not in _STOPWORDS and len(w) > 1]


def _grep_keyword(keyword: str, docs_dir: Path) -> dict[str, list[int]]:
    """Run grep for a single keyword, return {relative_path: [line_numbers]}."""
    try:
        result = subprocess.run(
            ["grep", "-rniI", "--include=*.md", keyword, str(docs_dir)],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except subprocess.TimeoutExpired:
        return {}

    hits: dict[str, list[int]] = defaultdict(list)
    for line in result.stdout.splitlines():
        # grep output format: filepath:lineno:content
        parts = line.split(":", 2)
        if len(parts) >= 2:
            filepath = parts[0]
            try:
                lineno = int(parts[1])
            except ValueError:
                continue
            # Store as relative path to docs_dir
            try:
                rel = str(Path(filepath).relative_to(docs_dir))
            except ValueError:
                rel = filepath
            hits[rel].append(lineno)
    return dict(hits)


def _merge_ranges(
    line_numbers: list[int], context: int, max_line: int
) -> list[tuple[int, int]]:
    """Merge line numbers with context into non-overlapping (start, end) ranges."""
    if not line_numbers:
        return []

    sorted_lines = sorted(set(line_numbers))
    ranges: list[tuple[int, int]] = []
    start = max(1, sorted_lines[0] - context)
    end = min(max_line, sorted_lines[0] + context)

    for lineno in sorted_lines[1:]:
        new_start = max(1, lineno - context)
        new_end = min(max_line, lineno + context)
        if new_start <= end + 1:
            # Overlapping or adjacent — extend
            end = new_end
        else:
            ranges.append((start, end))
            start = new_start
            end = new_end

    ranges.append((start, end))
    return ranges


def _extract_chunks(
    filepath: Path,
    rel_path: str,
    line_numbers: list[int],
    score: float,
    *,
    context_lines: int,
    max_chunks: int,
) -> list[DocChunk]:
    """Read a file and extract DocChunks around the matched lines."""
    try:
        all_lines = filepath.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return []

    max_line = len(all_lines)
    ranges = _merge_ranges(line_numbers, context_lines, max_line)

    chunks: list[DocChunk] = []
    for start, end in ranges[:max_chunks]:
        text = "\n".join(all_lines[start - 1 : end])  # 1-indexed → 0-indexed
        chunks.append(
            DocChunk(
                source=rel_path,
                line_start=start,
                line_end=end,
                text=text,
                score=score,
            )
        )
    return chunks


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------


class GrepRetriever(Retriever):
    """Grep-based document retriever over a local markdown corpus.

    Adapter of the Retriever seam (see retriever/base.py). Grep-specific
    knobs are fixed at construction; callers only see retrieve(query, top_k).
    """

    name: ClassVar[str] = "grep"

    def __init__(
        self,
        docs_dir: Path,
        *,
        max_chunks_per_file: int = 3,
        context_lines: int = 5,
    ) -> None:
        self.docs_dir = docs_dir
        self.max_chunks_per_file = max_chunks_per_file
        self.context_lines = context_lines

    def retrieve(self, query: str, *, top_k: int = 5) -> RetrievalResult:
        """Search the docs corpus and return ranked chunks."""
        keywords = tokenize_query(query)
        if not keywords:
            return RetrievalResult(query=query, chunks=[])

        # Accumulate per-file scores: number of distinct keywords matched.
        file_keyword_hits: dict[str, set[str]] = defaultdict(set)
        file_line_hits: dict[str, list[int]] = defaultdict(list)

        for kw in keywords:
            hits = _grep_keyword(kw, self.docs_dir)
            for rel_path, line_nums in hits.items():
                file_keyword_hits[rel_path].add(kw)
                file_line_hits[rel_path].extend(line_nums)

        # Rank by number of distinct keywords matched, then by total hits.
        ranked = sorted(
            file_keyword_hits.keys(),
            key=lambda f: (len(file_keyword_hits[f]), len(file_line_hits[f])),
            reverse=True,
        )

        # Extract chunks from top-K files.
        all_chunks: list[DocChunk] = []
        for rel_path in ranked[:top_k]:
            score = float(len(file_keyword_hits[rel_path])) / len(keywords)
            filepath = self.docs_dir / rel_path
            chunks = _extract_chunks(
                filepath,
                rel_path,
                file_line_hits[rel_path],
                score,
                context_lines=self.context_lines,
                max_chunks=self.max_chunks_per_file,
            )
            all_chunks.extend(chunks)

        return RetrievalResult(query=query, chunks=all_chunks)
