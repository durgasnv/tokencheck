from __future__ import annotations

from tokencheck import __version__
from tokencheck.domain import Message, TokenizerIdentity
from tokencheck.hashing import sha256_text
from tokencheck.tokenization.base import PromptEncoding


class ByteChatTokenizer:
    """Deterministic offline tokenizer used by the local reference model.

    Text tokens are UTF-8 bytes. Role and boundary markers are reserved token
    IDs above the byte range. It is intentionally simple, but counts are exact
    for the reference generator because the same IDs are consumed at runtime.
    """

    BOS = 256
    ROLE_IDS = {"system": 257, "user": 258, "assistant": 259, "tool": 260}
    END = 261
    GENERATION_PROMPT = 262
    CHAT_TEMPLATE = (
        "<bos>{for message: <role>{utf8(content)}<end>}<assistant-generation>"
    )

    def __init__(self, context_window: int = 8192) -> None:
        if context_window <= 0:
            raise ValueError("context_window must be positive")
        self._context_window = context_window

    @property
    def identity(self) -> TokenizerIdentity:
        return TokenizerIdentity(
            name="tokencheck/byte-chat",
            revision="1",
            implementation=f"{type(self).__module__}.{type(self).__qualname__}",
            implementation_version=__version__,
            chat_template_hash=sha256_text(self.CHAT_TEMPLATE),
        )

    @property
    def context_window(self) -> int:
        return self._context_window

    def encode_text(self, text: str) -> tuple[int, ...]:
        return tuple(text.encode("utf-8"))

    def decode_text(self, token_ids: tuple[int, ...]) -> str:
        if any(token < 0 or token > 255 for token in token_ids):
            raise ValueError("text token IDs must be bytes")
        return bytes(token_ids).decode("utf-8")

    def encode_prompt(self, messages: tuple[Message, ...]) -> PromptEncoding:
        if not messages:
            raise ValueError("at least one message is required")

        token_ids: list[int] = [self.BOS]
        serialized: list[str] = ["<bos>"]
        user_text_tokens = 0
        system_tokens = 0
        history_tokens = 0
        context_tokens = 0
        special_tokens = 1
        last_user_index = max(
            (index for index, message in enumerate(messages) if message.role == "user"),
            default=-1,
        )

        for index, message in enumerate(messages):
            content_ids = self.encode_text(message.content)
            token_ids.extend((self.ROLE_IDS[message.role], *content_ids, self.END))
            serialized.extend((f"<{message.role}>", message.content, "<end>"))
            special_tokens += 2
            if message.role == "system":
                system_tokens += len(content_ids)
            elif message.role == "tool":
                context_tokens += len(content_ids)
            elif message.role == "user" and index == last_user_index:
                user_text_tokens += len(content_ids)
            else:
                history_tokens += len(content_ids)

        token_ids.append(self.GENERATION_PROMPT)
        serialized.append("<assistant-generation>")
        special_tokens += 1
        if len(token_ids) > self.context_window:
            raise ValueError(
                f"serialized input has {len(token_ids)} tokens; "
                f"context window is {self.context_window}"
            )

        return PromptEncoding(
            token_ids=tuple(token_ids),
            serialized_text="".join(serialized),
            user_text_tokens=user_text_tokens,
            system_tokens=system_tokens,
            history_tokens=history_tokens,
            context_tokens=context_tokens,
            special_tokens=special_tokens,
        )
