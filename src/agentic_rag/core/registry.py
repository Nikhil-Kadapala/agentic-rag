from collections.abc import Callable
from typing import Any

from agentic_rag.core.stage import Stage


class StageRegistry:
    def __init__(self) -> None:
        self._stages: dict[str, type[Stage[Any, Any]]] = {}

    def register(self, name: str, cls: type[Stage[Any, Any]]) -> None:
        if name in self._stages:
            raise ValueError(f"Stage already registered: {name}")
        self._stages[name] = cls

    def get(self, name: str) -> type[Stage[Any, Any]]:
        try:
            return self._stages[name]
        except KeyError as exc:
            raise KeyError(f"Unknown stage: {name}") from exc

    def create(self, name: str, **cfg: Any) -> Stage[Any, Any]:
        return self.get(name)(**cfg)

    def names(self) -> list[str]:
        return sorted(self._stages)


_default = StageRegistry()


def default_registry() -> StageRegistry:
    """The process-wide registry that the ``@stage`` decorator populates."""
    return _default


def stage(name: str) -> Callable[[type[Stage[Any, Any]]], type[Stage[Any, Any]]]:
    def deco(cls: type[Stage[Any, Any]]) -> type[Stage[Any, Any]]:
        cls.name = name
        _default.register(name, cls)
        return cls

    return deco
