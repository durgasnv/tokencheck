from __future__ import annotations

from collections.abc import Callable

from tokencheck.generation.base import LocalGenerator
from tokencheck.generation.echo import EchoGenerator


class GeneratorRegistry:
    def __init__(self) -> None:
        self._factories: dict[str, Callable[[], LocalGenerator]] = {}

    def register(self, name: str, factory: Callable[[], LocalGenerator]) -> None:
        if name in self._factories:
            raise ValueError(f"generator already registered: {name}")
        self._factories[name] = factory

    def create(self, name: str) -> LocalGenerator:
        try:
            return self._factories[name]()
        except KeyError as error:
            available = ", ".join(sorted(self._factories)) or "none"
            raise KeyError(f"unknown model {name!r}; available: {available}") from error

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))


def default_registry() -> GeneratorRegistry:
    registry = GeneratorRegistry()
    registry.register("echo", EchoGenerator)
    return registry
