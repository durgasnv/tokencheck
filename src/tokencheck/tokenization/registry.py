from __future__ import annotations

from collections.abc import Callable

from tokencheck.tokenization.base import LocalTokenizer
from tokencheck.tokenization.byte import ByteChatTokenizer


class TokenizerRegistry:
    def __init__(self) -> None:
        self._factories: dict[str, Callable[[], LocalTokenizer]] = {}

    def register(self, name: str, factory: Callable[[], LocalTokenizer]) -> None:
        if name in self._factories:
            raise ValueError(f"tokenizer already registered: {name}")
        self._factories[name] = factory

    def create(self, name: str) -> LocalTokenizer:
        try:
            factory = self._factories[name]
        except KeyError as error:
            available = ", ".join(sorted(self._factories)) or "none"
            raise KeyError(f"unknown tokenizer {name!r}; available: {available}") from error
        return factory()

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))


def default_registry() -> TokenizerRegistry:
    registry = TokenizerRegistry()
    registry.register("byte-chat-v1", ByteChatTokenizer)
    return registry
