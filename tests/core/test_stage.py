import inspect
from uuid import UUID

import pytest
from pydantic import BaseModel

from agentic_rag.core.metrics import LATENCY_MS
from agentic_rag.core.stage import Stage, StageError, StageResult, StageStatus, TraceContext


class EchoInput(BaseModel):
    text: str


class EchoOutput(BaseModel):
    text: str


class EchoStage(Stage[EchoInput, EchoOutput]):
    name = "echo"
    input_model = EchoInput
    output_model = EchoOutput

    async def _run(self, inp: EchoInput) -> EchoOutput:
        return EchoOutput(text=inp.text)


class ExpectedFailureStage(EchoStage):
    name = "expected_failure"

    async def _run(self, inp: EchoInput) -> EchoOutput:
        raise StageError(f"declared failure for {inp.text}")


class UnexpectedFailureStage(EchoStage):
    name = "unexpected_failure"

    async def _run(self, inp: EchoInput) -> EchoOutput:
        raise KeyError(inp.text)


@pytest.mark.asyncio
async def test_stage_run_valid_input_returns_ok_with_latency_and_trace_lineage() -> None:
    trace = TraceContext(trace_id="trace-1", parent_span_id="parent-1")

    result = await EchoStage().run(EchoInput(text="hello"), trace=trace)

    assert result.status == StageStatus.OK
    assert result.stage == "echo"
    assert result.data == EchoOutput(text="hello")
    assert result.metrics[LATENCY_MS] > 0
    assert UUID(result.span_id)
    assert result.trace_id == "trace-1"
    assert result.parent_span_id == "parent-1"


@pytest.mark.asyncio
async def test_stage_run_validation_failure_returns_error_envelope() -> None:
    trace = TraceContext(trace_id="trace-1")

    result = await EchoStage().run({"text": 123}, trace=trace)  # type: ignore[arg-type]

    assert result.status == StageStatus.ERROR
    assert result.data is None
    assert result.errors
    assert "Input should be a valid string" in result.errors[0]
    assert result.trace_id == "trace-1"
    assert UUID(result.span_id)


@pytest.mark.asyncio
async def test_stage_error_returns_error_envelope() -> None:
    result = await ExpectedFailureStage().run(
        EchoInput(text="known"),
        trace=TraceContext(trace_id="trace-1"),
    )

    assert result.status == StageStatus.ERROR
    assert result.errors == ["declared failure for known"]


@pytest.mark.asyncio
async def test_unexpected_exception_propagates() -> None:
    with pytest.raises(KeyError):
        await UnexpectedFailureStage().run(
            EchoInput(text="boom"),
            trace=TraceContext(trace_id="trace-1"),
        )


def test_stage_run_is_coroutine_function() -> None:
    assert inspect.iscoroutinefunction(EchoStage.run)


def test_stage_result_constructors_set_statuses() -> None:
    trace = TraceContext(trace_id="trace-1", parent_span_id="parent-1")
    data = EchoOutput(text="hello")

    ok = StageResult[EchoOutput].ok("echo", data, trace=trace, span_id="span-1")
    fail = StageResult[EchoOutput].fail("echo", ["bad"], trace=trace, span_id="span-2")
    skipped = StageResult[EchoOutput].skipped("echo", trace=trace, span_id="span-3")
    partial = StageResult[EchoOutput].partial(
        "echo",
        data,
        ["partial"],
        trace=trace,
        span_id="span-4",
    )

    assert ok.status == StageStatus.OK
    assert ok.data == data
    assert fail.status == StageStatus.ERROR
    assert fail.errors == ["bad"]
    assert skipped.status == StageStatus.SKIPPED
    assert skipped.data is None
    assert partial.status == StageStatus.PARTIAL
    assert partial.data == data
    assert partial.errors == ["partial"]
    assert partial.trace_id == "trace-1"
    assert partial.parent_span_id == "parent-1"
