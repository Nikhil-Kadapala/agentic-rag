"""Tests for heading-aware markdown chunker."""

import pytest

from agentic_rag.chunker import (
    MarkdownChunker,
    chunk_markdown,
    estimate_tokens,
    format_chunk_text,
    make_chunker,
)


def test_markdown_chunker_is_the_seam_wrapper() -> None:
    content = "# Title\n\nBody text.\n\n## Section\n\nMore text.\n"
    chunker = MarkdownChunker(max_tokens=100, overlap_ratio=0.1)
    assert chunker.name == "markdown"
    assert chunker.chunk(content, "a.md") == chunk_markdown(
        content, "a.md", max_tokens=100, overlap_ratio=0.1
    )


def test_make_chunker_returns_markdown() -> None:
    chunker = make_chunker("markdown", max_tokens=500)
    assert isinstance(chunker, MarkdownChunker)
    assert chunker.max_tokens == 500


def test_make_chunker_unknown_raises() -> None:
    with pytest.raises(KeyError):
        make_chunker("pdf")


def test_basic_splitting() -> None:
    content = """# Main Title

Some text here.

## Section One

More text.

### Subsection One-A

Deep text.
"""
    chunks = chunk_markdown(content, "test.md")
    assert len(chunks) == 3

    # First chunk: Main title
    assert chunks[0].headers == ["Main Title"]
    assert chunks[0].line_start == 1
    assert chunks[0].line_end == 4

    # Second chunk: Section One
    assert chunks[1].headers == ["Main Title", "Section One"]
    assert chunks[1].line_start == 5
    assert chunks[1].line_end == 8

    # Third chunk: Subsection One-A
    assert chunks[2].headers == ["Main Title", "Section One", "Subsection One-A"]
    assert chunks[2].line_start == 9
    assert chunks[2].line_end == 11


def test_tiny_chunks_merged() -> None:
    # A tiny chunk should be merged if it is < 250 characters and under same header tree
    content = """# Scrape

## Merged Section
Short text.

## Keep Section
Very long text that exceeds the limit: lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur.
"""
    chunks = chunk_markdown(content, "test.md")
    # "Merged Section" has headers ["Scrape", "Merged Section"]
    # Because H2 is small, it gets merged with the first chunk (which is the file start block)
    # So we should have fewer chunks
    assert len(chunks) == 2
    assert "Merged Section" in "\n".join(chunks[0].lines)


def test_formatting_includes_header_hierarchy() -> None:
    content = """# Level 1

## Level 2

### Level 3
Some content here.
"""
    chunks = chunk_markdown(content, "test.md")
    assert len(chunks) == 1
    formatted = format_chunk_text(chunks[0])
    
    assert "Section: Level 1 > Level 2 > Level 3" in formatted
    assert "Some content here." in formatted


def test_oversized_section_is_split_with_overlap() -> None:
    # One section whose body far exceeds a tiny token budget must be split into
    # multiple sub-chunks, each within budget, and covering the whole section.
    body_lines = [f"Line {i} with several descriptive words here." for i in range(40)]
    content = "# Big Section\n\n" + "\n".join(body_lines)

    chunks = chunk_markdown(content, "big.md", max_tokens=30, overlap_ratio=0.2)

    assert len(chunks) > 1
    for chunk in chunks:
        assert estimate_tokens("\n".join(chunk.lines)) <= 30
        # Every sub-chunk inherits the parent header breadcrumb.
        assert chunk.headers == ["Big Section"]

    # Contiguous coverage: first sub-chunk starts at the section start, last ends
    # at the section end, and windows overlap (next start <= previous end).
    assert chunks[0].line_start == 1
    assert chunks[-1].line_end == len(content.splitlines())
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.line_start <= prev.line_end


def test_small_section_not_split() -> None:
    content = "# Small\n\nJust a short paragraph.\n"
    chunks = chunk_markdown(content, "small.md", max_tokens=1800)
    assert len(chunks) == 1


def test_single_giant_line_is_word_split() -> None:
    giant = " ".join(f"word{i}" for i in range(300))
    content = f"# Giant\n\n{giant}\n"
    chunks = chunk_markdown(content, "giant.md", max_tokens=20, overlap_ratio=0.1)

    assert len(chunks) > 1
    for chunk in chunks:
        assert estimate_tokens("\n".join(chunk.lines)) <= 20
