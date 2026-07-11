"""LLM-powered answer generator.

Takes a query and retrieved DocChunks, builds a grounded prompt,
calls Google Gemini, and returns a GenerationResult.
"""

from __future__ import annotations

from typing import ClassVar

from google import genai

from agentic_rag.core.types import DocChunk, GenerationResult, RetrievalResult
from agentic_rag.generator.base import Generator

_SYSTEM_PROMPT = """\
You are a helpful technical assistant that answers questions about Firecrawl \
based solely on the provided documentation excerpts.

Rules:
1. Answer using ONLY the information in the provided context chunks.
2. Cite sources by file path when referencing specific information (e.g. "see features/scrape.md").
3. If the context does not contain enough information to answer, say so honestly.
4. Keep answers concise and practical — prefer code examples when available.
5. Use markdown formatting for readability.
"""


def _build_context_prompt(query: str, chunks: list[DocChunk]) -> str:
    """Build the user prompt with retrieved context."""
    if not chunks:
        return (
            f"Question: {query}\n\n"
            "No relevant documentation was found. "
            "Please let the user know you couldn't find an answer."
        )

    context_parts: list[str] = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(
            f"--- Chunk {i} [source: {chunk.source}, "
            f"lines {chunk.line_start}-{chunk.line_end}] ---\n"
            f"{chunk.text}\n"
        )

    context_block = "\n".join(context_parts)
    return (
        f"Context:\n{context_block}\n\n"
        f"Question: {query}\n\n"
        "Answer the question based on the context above."
    )


class LlmGenerator(Generator):
    """Generates answers from retrieved context using Google Gemini.

    Adapter of the Generator seam (see generator/base.py). Model and
    credentials are fixed at construction; callers only see generate().
    """

    name: ClassVar[str] = "gemini"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "gemini-2.5-flash",
    ) -> None:
        self.model = model
        self._client = genai.Client(api_key=api_key) if api_key else genai.Client()

    def generate(self, query: str, retrieval: RetrievalResult) -> GenerationResult:
        """Generate a grounded answer from retrieved chunks."""
        prompt = _build_context_prompt(query, retrieval.chunks)

        response = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=genai.types.GenerateContentConfig(
                system_instruction=_SYSTEM_PROMPT,
                temperature=0.0,
            ),
        )

        answer = response.text or "No response generated."

        return GenerationResult(
            answer=answer,
            sources=retrieval.chunks,
        )
