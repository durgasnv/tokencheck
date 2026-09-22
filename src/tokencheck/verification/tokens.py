from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field

from tokencheck.domain import GenerationParameters, Message, ModelIdentity, TokenizerIdentity
from tokencheck.generation.base import LocalGenerator
from tokencheck.hashing import sha256_json


class VerificationModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TokenGoldenFixture(VerificationModel):
    fixture_id: str
    messages: tuple[Message, ...]
    tokenizer_name: str
    tokenizer_revision: str
    chat_template_hash: str
    expected_input_tokens: int = Field(gt=0)
    expected_token_ids_hash: str
    reviewed_by: str


class TokenFixtureResult(VerificationModel):
    fixture_id: str
    passed: bool
    observed_input_tokens: int = Field(ge=0)
    observed_token_ids_hash: str
    failures: tuple[str, ...]


class TokenVerificationReport(VerificationModel):
    model: ModelIdentity
    tokenizer: TokenizerIdentity
    fixtures: tuple[TokenFixtureResult, ...]
    passed: bool
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def capture_fixture(
    fixture_id: str,
    messages: tuple[Message, ...],
    generator: LocalGenerator,
    reviewed_by: str,
) -> TokenGoldenFixture:
    if not fixture_id.strip() or not reviewed_by.strip():
        raise ValueError("fixture ID and reviewer are required")
    prompt = generator.tokenizer.encode_prompt(messages)
    return TokenGoldenFixture(
        fixture_id=fixture_id,
        messages=messages,
        tokenizer_name=generator.tokenizer.identity.name,
        tokenizer_revision=generator.tokenizer.identity.revision,
        chat_template_hash=generator.tokenizer.identity.chat_template_hash,
        expected_input_tokens=len(prompt.token_ids),
        expected_token_ids_hash=sha256_json(prompt.token_ids),
        reviewed_by=reviewed_by,
    )


def verify_token_fixtures(
    generator: LocalGenerator,
    fixtures: tuple[TokenGoldenFixture, ...],
) -> TokenVerificationReport:
    if not fixtures:
        raise ValueError("at least one golden token fixture is required")
    results: list[TokenFixtureResult] = []
    identity = generator.tokenizer.identity
    for fixture in fixtures:
        failures: list[str] = []
        first = generator.tokenizer.encode_prompt(fixture.messages)
        second = generator.tokenizer.encode_prompt(fixture.messages)
        observed_hash = sha256_json(first.token_ids)
        if first.token_ids != second.token_ids:
            failures.append("tokenization is not repeatable")
        if identity.name != fixture.tokenizer_name:
            failures.append("tokenizer name changed")
        if identity.revision != fixture.tokenizer_revision:
            failures.append("tokenizer revision changed")
        if identity.chat_template_hash != fixture.chat_template_hash:
            failures.append("chat template hash changed")
        if len(first.token_ids) != fixture.expected_input_tokens:
            failures.append("input token count changed")
        if observed_hash != fixture.expected_token_ids_hash:
            failures.append("input token IDs changed")
        generated = generator.generate(
            fixture.messages,
            first,
            GenerationParameters(max_new_tokens=1, temperature=0),
        )
        if generated.input_token_ids != first.token_ids:
            failures.append("generator consumed different token IDs")
        results.append(TokenFixtureResult(
            fixture_id=fixture.fixture_id,
            passed=not failures,
            observed_input_tokens=len(first.token_ids),
            observed_token_ids_hash=observed_hash,
            failures=tuple(failures),
        ))
    result_tuple = tuple(results)
    return TokenVerificationReport(
        model=generator.identity,
        tokenizer=identity,
        fixtures=result_tuple,
        passed=all(result.passed for result in result_tuple),
    )
