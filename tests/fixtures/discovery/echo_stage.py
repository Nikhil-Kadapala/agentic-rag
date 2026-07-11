from pydantic import BaseModel

from agentic_rag.core.registry import stage
from agentic_rag.core.stage import Stage


class FixtureEchoInput(BaseModel):
    value: str


class FixtureEchoOutput(BaseModel):
    value: str


@stage("fixture_echo")
class FixtureEchoStage(Stage[FixtureEchoInput, FixtureEchoOutput]):
    input_model = FixtureEchoInput
    output_model = FixtureEchoOutput

    async def _run(self, inp: FixtureEchoInput) -> FixtureEchoOutput:
        return FixtureEchoOutput(value=inp.value)
