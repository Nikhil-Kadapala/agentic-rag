import pytest
from pydantic import ValidationError

from agentic_rag.core.types import Candidate, Chunk, Granularity, LayoutType, Query, TextSource


def make_chunk() -> Chunk:
    return Chunk(
        id="chunk-1",
        doc_name="doc.pdf",
        domain="finance",
        page_id=1,
        layout_id=None,
        type=LayoutType.TEXT,
        bbox=(0.0, 1.0, 2.0, 3.0),
        granularity=Granularity.PAGE,
        text_source=TextSource.NATIVE,
        text="Revenue increased.",
    )


def test_chunk_round_trips_through_pydantic_without_layout_granularity_invariant() -> None:
    chunk = make_chunk()

    dumped = chunk.model_dump(mode="json")
    restored = Chunk.model_validate(dumped)

    assert restored == chunk
    assert restored.granularity == Granularity.PAGE
    assert restored.layout_id is None


def test_candidate_round_trips_through_pydantic() -> None:
    candidate = Candidate(chunk=make_chunk(), score=0.91, rank=1, source_path="text")

    restored = Candidate.model_validate(candidate.model_dump(mode="json"))

    assert restored == candidate


def test_query_round_trips_with_default_rewritten_list() -> None:
    query = Query(id="query-1", text="What changed?")

    restored = Query.model_validate(query.model_dump(mode="json"))

    assert restored == query
    assert restored.rewritten == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("type", "chart"),
        ("granularity", "section"),
        ("text_source", "manual"),
    ],
)
def test_enum_fields_reject_invalid_values(field: str, value: str) -> None:
    payload = make_chunk().model_dump(mode="json")
    payload[field] = value

    with pytest.raises(ValidationError):
        Chunk.model_validate(payload)
