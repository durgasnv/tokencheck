import pytest
from pydantic import ValidationError

from tokencheck.domain import TokenMeasurement, TokenizerIdentity


def test_token_total_must_be_consistent() -> None:
    identity = TokenizerIdentity(
        name="test", revision="1", implementation="test", implementation_version="1",
        chat_template_hash="0" * 64,
    )
    with pytest.raises(ValidationError, match="total_tokens"):
        TokenMeasurement(
            tokenizer=identity,
            user_text_tokens=1,
            system_tokens=0,
            history_tokens=0,
            serialized_input_tokens=2,
            output_tokens=3,
            total_tokens=99,
            special_tokens=1,
            characters_in=1,
            characters_out=1,
            bytes_in=1,
            bytes_out=1,
            context_window=100,
        )
