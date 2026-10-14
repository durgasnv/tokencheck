from __future__ import annotations

from pathlib import Path
from typing import Any

from tokencheck.domain import Message, TokenizerIdentity
from tokencheck.hashing import sha256_text
from tokencheck.tokenization.base import PromptEncoding


class HuggingFaceLocalTokenizer:
    """Tokenizer adapter that only loads manually provisioned local assets."""

    def __init__(self, model_path: Path, revision: str, context_window: int) -> None:
        resolved = model_path.resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"local tokenizer directory not found: {resolved}")
        try:
            import transformers
            from transformers import AutoTokenizer
        except ImportError as error:
            raise RuntimeError(
                "local Hugging Face support requires the 'huggingface' optional dependencies"
            ) from error
        self._transformers_version = transformers.__version__
        self._path = resolved
        self._revision = revision
        self._context_window = context_window
        self._tokenizer: Any = AutoTokenizer.from_pretrained(
            str(resolved), local_files_only=True, trust_remote_code=False
        )
        if not self._tokenizer.chat_template:
            raise ValueError("local tokenizer has no chat template")

    @property
    def identity(self) -> TokenizerIdentity:
        return TokenizerIdentity(
            name=self._path.name,
            revision=self._revision,
            implementation="transformers.AutoTokenizer",
            implementation_version=self._transformers_version,
            chat_template_hash=sha256_text(self._tokenizer.chat_template),
        )

    @property
    def context_window(self) -> int:
        return self._context_window

    def encode_text(self, text: str) -> tuple[int, ...]:
        return tuple(self._tokenizer.encode(text, add_special_tokens=False))

    def decode_text(self, token_ids: tuple[int, ...]) -> str:
        return self._tokenizer.decode(token_ids, skip_special_tokens=True)

    def encode_prompt(self, messages: tuple[Message, ...]) -> PromptEncoding:
        conversation = [message.model_dump(exclude_none=True) for message in messages]
        token_ids = tuple(
            self._tokenizer.apply_chat_template(
                conversation, tokenize=True, add_generation_prompt=True
            )
        )
        if len(token_ids) > self.context_window:
            raise ValueError(
                f"serialized input has {len(token_ids)} tokens; "
                f"context window is {self.context_window}"
            )
        serialized = self._tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )
        last_user_index = max(
            (index for index, message in enumerate(messages) if message.role == "user"),
            default=-1,
        )
        user_count = sum(
            len(self.encode_text(message.content))
            for index, message in enumerate(messages)
            if message.role == "user" and index == last_user_index
        )
        system_count = sum(
            len(self.encode_text(message.content))
            for message in messages
            if message.role == "system"
        )
        context_count = sum(
            len(self.encode_text(message.content))
            for message in messages
            if message.role == "tool"
        )
        history_count = sum(
            len(self.encode_text(message.content))
            for index, message in enumerate(messages)
            if message.role not in {"system", "tool"} and not (
                message.role == "user" and index == last_user_index
            )
        )
        content_count = user_count + system_count + history_count + context_count
        return PromptEncoding(
            token_ids=token_ids,
            serialized_text=serialized,
            user_text_tokens=user_count,
            system_tokens=system_count,
            history_tokens=history_count,
            context_tokens=context_count,
            special_tokens=max(0, len(token_ids) - content_count),
        )
