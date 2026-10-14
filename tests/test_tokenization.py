import pytest

from tokencheck.domain import Message
from tokencheck.tokenization.byte import ByteChatTokenizer
from tokencheck.tokenization.huggingface import HuggingFaceLocalTokenizer


def test_byte_tokenizer_counts_exact_prompt_tokens() -> None:
    tokenizer = ByteChatTokenizer()
    messages = (
        Message(role="system", content="Be brief."),
        Message(role="user", content="old"),
        Message(role="assistant", content="ok"),
        Message(role="tool", content="retrieved context"),
        Message(role="user", content="café 🚀 नमस्ते"),
    )

    encoded = tokenizer.encode_prompt(messages)

    content_tokens = sum(len(message.content.encode("utf-8")) for message in messages)
    expected_special = 1 + (2 * len(messages)) + 1
    assert len(encoded.token_ids) == content_tokens + expected_special
    assert encoded.special_tokens == expected_special
    assert encoded.system_tokens == len("Be brief.".encode())
    assert encoded.user_text_tokens == len("café 🚀 नमस्ते".encode())
    assert encoded.history_tokens == len("old".encode()) + len("ok".encode())
    assert encoded.context_tokens == len("retrieved context".encode())


@pytest.mark.parametrize("text", ["", "ascii", "café", "🚀", "नमस्ते", "line\nbreak"])
def test_text_encoding_round_trips_unicode(text: str) -> None:
    tokenizer = ByteChatTokenizer()
    assert tokenizer.decode_text(tokenizer.encode_text(text)) == text


def test_context_limit_is_explicit() -> None:
    tokenizer = ByteChatTokenizer(context_window=5)
    with pytest.raises(ValueError, match="context window"):
        tokenizer.encode_prompt((Message(role="user", content="too long"),))


def test_chat_template_identity_is_stable() -> None:
    first = ByteChatTokenizer().identity
    second = ByteChatTokenizer().identity
    assert first == second
    assert len(first.chat_template_hash) == 64


def test_huggingface_adapter_requires_existing_local_assets(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="local tokenizer directory"):
        HuggingFaceLocalTokenizer(tmp_path / "missing", "revision", 1024)
