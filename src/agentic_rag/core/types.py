from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class Granularity(str, Enum):
    PAGE = "page"
    LAYOUT = "layout"


class TextSource(str, Enum):
    VLM = "vlm"
    OCR = "ocr"
    NATIVE = "native"


class LayoutType(str, Enum):
    TEXT = "text"
    TITLE = "title"
    TABLE = "table"
    IMAGE = "image"
    EQUATION = "equation"


class Chunk(BaseModel):
    id: str
    doc_name: str
    domain: str
    page_id: int
    layout_id: int | None = None
    type: LayoutType
    bbox: tuple[float, float, float, float] | None = None
    granularity: Granularity
    text_source: TextSource
    text: str


class Candidate(BaseModel):
    chunk: Chunk
    score: float
    rank: int
    source_path: Literal["text", "visual"]


class Query(BaseModel):
    id: str
    text: str
    rewritten: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# RAG pipeline types (doc-search use case)
# ---------------------------------------------------------------------------


class DocChunk(BaseModel):
    """A retrieved text snippet from a markdown document."""

    source: str  # relative file path, e.g. "features/scrape.md"
    line_start: int
    line_end: int
    text: str
    score: float = 0.0


class RetrievalResult(BaseModel):
    """Output of a retriever stage."""

    query: str
    chunks: list[DocChunk] = Field(default_factory=list)


class GenerationResult(BaseModel):
    """Output of a generator stage."""

    answer: str
    sources: list[DocChunk] = Field(default_factory=list)


class IndexingResult(BaseModel):
    """Output of the index stage: what was built and where it landed."""

    docs_dir: str
    index_path: str
    files: int
    chunks: int
    oversized_chunks: int
    embedded: bool
    index_bytes: int
