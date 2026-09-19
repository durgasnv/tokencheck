from __future__ import annotations

from typing import Protocol

from tokencheck.domain import (
    GenerationParameters,
    GenerationResult,
    Message,
    ModelIdentity,
)
from tokencheck.tokenization.base import LocalTokenizer, PromptEncoding


class LocalGenerator(Protocol):
    @property
    def identity(self) -> ModelIdentity: ...

    @property
    def tokenizer(self) -> LocalTokenizer: ...

    def generate(
        self,
        messages: tuple[Message, ...],
        prompt: PromptEncoding,
        parameters: GenerationParameters,
    ) -> GenerationResult: ...
