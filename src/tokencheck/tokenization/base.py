from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, ConfigDict

from tokencheck.domain import Message, TokenizerIdentity


class PromptEncoding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    token_ids: tuple[int, ...]
    serialized_text: str
    user_text_tokens: int
    system_tokens: int
    history_tokens: int
    context_tokens: int
    special_tokens: int
    truncated: bool = False
    truncation_policy: str = "none"


class LocalTokenizer(Protocol):
    @property
    def identity(self) -> TokenizerIdentity: ...

    @property
    def context_window(self) -> int: ...

    def encode_prompt(self, messages: tuple[Message, ...]) -> PromptEncoding: ...

    def encode_text(self, text: str) -> tuple[int, ...]: ...

    def decode_text(self, token_ids: tuple[int, ...]) -> str: ...
