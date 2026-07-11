import time
from abc import ABC, abstractmethod
from enum import Enum
from typing import Generic, TypeVar
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError

from agentic_rag.core.metrics import LATENCY_MS

TIn = TypeVar("TIn", bound=BaseModel)
TOut = TypeVar("TOut", bound=BaseModel)


class StageStatus(str, Enum):
    OK = "ok"
    ERROR = "error"
    SKIPPED = "skipped"
    PARTIAL = "partial"


class StageError(Exception):
    """Declared, expected failure. Caught by Stage.run into an ERROR envelope."""


class TraceContext(BaseModel):
    trace_id: str
    parent_span_id: str | None = None


class StageResult(BaseModel, Generic[TOut]):
    stage: str
    status: StageStatus
    data: TOut | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    errors: list[str] = Field(default_factory=list)

    @classmethod
    def ok(
        cls,
        stage: str,
        data: TOut,
        *,
        trace: TraceContext,
        span_id: str,
        metrics: dict[str, float] | None = None,
    ) -> "StageResult[TOut]":
        return cls(
            stage=stage,
            status=StageStatus.OK,
            data=data,
            metrics=metrics or {},
            trace_id=trace.trace_id,
            span_id=span_id,
            parent_span_id=trace.parent_span_id,
        )

    @classmethod
    def fail(
        cls,
        stage: str,
        errors: list[str],
        *,
        trace: TraceContext,
        span_id: str,
        metrics: dict[str, float] | None = None,
    ) -> "StageResult[TOut]":
        return cls(
            stage=stage,
            status=StageStatus.ERROR,
            metrics=metrics or {},
            trace_id=trace.trace_id,
            span_id=span_id,
            parent_span_id=trace.parent_span_id,
            errors=errors,
        )

    @classmethod
    def skipped(
        cls,
        stage: str,
        *,
        trace: TraceContext,
        span_id: str,
        metrics: dict[str, float] | None = None,
    ) -> "StageResult[TOut]":
        return cls(
            stage=stage,
            status=StageStatus.SKIPPED,
            metrics=metrics or {},
            trace_id=trace.trace_id,
            span_id=span_id,
            parent_span_id=trace.parent_span_id,
        )

    @classmethod
    def partial(
        cls,
        stage: str,
        data: TOut,
        errors: list[str],
        *,
        trace: TraceContext,
        span_id: str,
        metrics: dict[str, float] | None = None,
    ) -> "StageResult[TOut]":
        return cls(
            stage=stage,
            status=StageStatus.PARTIAL,
            data=data,
            metrics=metrics or {},
            trace_id=trace.trace_id,
            span_id=span_id,
            parent_span_id=trace.parent_span_id,
            errors=errors,
        )


class Stage(ABC, Generic[TIn, TOut]):
    name: str
    input_model: type[TIn]
    output_model: type[TOut]

    async def run(self, inp: TIn, *, trace: TraceContext) -> StageResult[TOut]:
        span_id = str(uuid4())
        started_at = time.perf_counter()

        try:
            validated_input = self.input_model.model_validate(inp)
        except ValidationError as exc:
            return StageResult[TOut].fail(
                self.name,
                [str(exc)],
                trace=trace,
                span_id=span_id,
                metrics=self._latency_metric(started_at),
            )

        try:
            data = await self._run(validated_input)
        except StageError as exc:
            return StageResult[TOut].fail(
                self.name,
                [str(exc)],
                trace=trace,
                span_id=span_id,
                metrics=self._latency_metric(started_at),
            )

        return StageResult[TOut].ok(
            self.name,
            self.output_model.model_validate(data),
            trace=trace,
            span_id=span_id,
            metrics=self._latency_metric(started_at),
        )

    @abstractmethod
    async def _run(self, inp: TIn) -> TOut: ...

    @staticmethod
    def _latency_metric(started_at: float) -> dict[str, float]:
        return {LATENCY_MS: (time.perf_counter() - started_at) * 1000}
