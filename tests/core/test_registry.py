import importlib

import pytest
from pydantic import BaseModel

from agentic_rag.core.registry import StageRegistry, _default, stage
from agentic_rag.core.stage import Stage


class RegistryInput(BaseModel):
    value: str


class RegistryOutput(BaseModel):
    value: str


class RegistryStage(Stage[RegistryInput, RegistryOutput]):
    name = "registry"
    input_model = RegistryInput
    output_model = RegistryOutput

    def __init__(self, suffix: str = "") -> None:
        self.suffix = suffix

    async def _run(self, inp: RegistryInput) -> RegistryOutput:
        return RegistryOutput(value=f"{inp.value}{self.suffix}")


def test_registry_register_get_create_and_names() -> None:
    registry = StageRegistry()

    registry.register("registry", RegistryStage)

    assert registry.get("registry") is RegistryStage
    assert isinstance(registry.create("registry", suffix="!"), RegistryStage)
    assert registry.names() == ["registry"]


def test_registry_duplicate_name_raises() -> None:
    registry = StageRegistry()
    registry.register("registry", RegistryStage)

    with pytest.raises(ValueError, match="Stage already registered"):
        registry.register("registry", RegistryStage)


def test_registry_unknown_name_raises_on_get_and_create() -> None:
    registry = StageRegistry()

    with pytest.raises(KeyError, match="Unknown stage"):
        registry.get("missing")

    with pytest.raises(KeyError, match="Unknown stage"):
        registry.create("missing")


def test_stage_decorator_registers_class_and_sets_name() -> None:
    generated_name = "decorated_registry_stage"
    if generated_name in _default.names():
        pytest.skip("decorator smoke name already registered in this process")

    @stage(generated_name)
    class DecoratedRegistryStage(RegistryStage):
        pass

    assert DecoratedRegistryStage.name == generated_name
    assert _default.get(generated_name) is DecoratedRegistryStage


def test_explicit_discovery_smoke_imports_aggregator() -> None:
    module_name = "tests.fixtures.discovery"
    expected_name = "fixture_echo"

    if expected_name not in _default.names():
        importlib.import_module(module_name)

    assert expected_name in _default.names()
