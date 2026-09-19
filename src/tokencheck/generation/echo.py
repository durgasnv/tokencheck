from __future__ import annotations

from time import perf_counter

from tokencheck import __version__
from tokencheck.domain import (
    GenerationParameters,
    GenerationResult,
    Message,
    ModelIdentity,
)
from tokencheck.tokenization.base import PromptEncoding
from tokencheck.tokenization.byte import ByteChatTokenizer


class EchoGenerator:
    """Deterministic reference generator for offline integration and replay."""

    def __init__(self, tokenizer: ByteChatTokenizer | None = None) -> None:
        self._tokenizer = tokenizer or ByteChatTokenizer()

    @property
    def identity(self) -> ModelIdentity:
        return ModelIdentity(
            name="tokencheck/echo",
            revision="1",
            runtime="tokencheck",
            runtime_version=__version__,
        )

    @property
    def tokenizer(self) -> ByteChatTokenizer:
        return self._tokenizer

    def generate(
        self,
        messages: tuple[Message, ...],
        prompt: PromptEncoding,
        parameters: GenerationParameters,
    ) -> GenerationResult:
        started = perf_counter()
        last_user = next(
            (message.content for message in reversed(messages) if message.role == "user"),
            "",
        )
        response = f"Echo: {last_user}"
        output_ids = self.tokenizer.encode_text(response)
        finish_reason = "stop"
        if len(output_ids) > parameters.max_new_tokens:
            output_ids = output_ids[: parameters.max_new_tokens]
            while output_ids:
                try:
                    response = self.tokenizer.decode_text(output_ids)
                    break
                except UnicodeDecodeError:
                    output_ids = output_ids[:-1]
            else:
                response = ""
            finish_reason = "length"
        return GenerationResult(
            response=response,
            finish_reason=finish_reason,
            latency_ms=(perf_counter() - started) * 1000,
            input_token_ids=prompt.token_ids,
            output_token_ids=output_ids,
            metadata={"deterministic": True},
        )
