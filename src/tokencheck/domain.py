from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


def utc_now() -> datetime:
    return datetime.now(UTC)


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Message(FrozenModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: str | None = None


class GenerationParameters(FrozenModel):
    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_new_tokens: int = Field(default=512, gt=0)
    seed: int = 0


class ModelIdentity(FrozenModel):
    name: str
    revision: str
    adapter_revision: str | None = None
    quantization: str | None = None
    runtime: str
    runtime_version: str
    local_path: str | None = None


class TokenizerIdentity(FrozenModel):
    name: str
    revision: str
    implementation: str
    implementation_version: str
    chat_template_hash: str


class TokenMeasurement(FrozenModel):
    tokenizer: TokenizerIdentity
    method: Literal["local_exact", "local_estimate"] = "local_exact"
    user_text_tokens: int = Field(ge=0)
    system_tokens: int = Field(ge=0)
    history_tokens: int = Field(ge=0)
    serialized_input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    special_tokens: int = Field(ge=0)
    characters_in: int = Field(ge=0)
    characters_out: int = Field(ge=0)
    bytes_in: int = Field(ge=0)
    bytes_out: int = Field(ge=0)
    context_window: int = Field(gt=0)
    truncated: bool = False
    truncation_policy: str = "none"

    @model_validator(mode="after")
    def totals_are_consistent(self) -> "TokenMeasurement":
        if self.total_tokens != self.serialized_input_tokens + self.output_tokens:
            raise ValueError("total_tokens must equal input plus output tokens")
        return self


class GenerationResult(FrozenModel):
    response: str
    finish_reason: Literal["stop", "length", "error"] = "stop"
    latency_ms: float = Field(ge=0)
    input_token_ids: tuple[int, ...]
    output_token_ids: tuple[int, ...]
    metadata: dict[str, Any] = Field(default_factory=dict)


class WorkflowStatus(StrEnum):
    GENERATED = "generated"
    FAILED = "failed"


class InteractionRecord(FrozenModel):
    schema_version: str = "1.0.0"
    interaction_id: UUID = Field(default_factory=uuid4)
    client_request_id: str
    created_at: datetime = Field(default_factory=utc_now)
    status: WorkflowStatus
    messages: tuple[Message, ...]
    model: ModelIdentity
    parameters: GenerationParameters
    generation: GenerationResult
    tokens: TokenMeasurement
    prompt_artifact_sha256: str
    response_artifact_sha256: str
    code_version: str

    @model_validator(mode="after")
    def generation_and_measurement_agree(self) -> "InteractionRecord":
        if len(self.generation.input_token_ids) != self.tokens.serialized_input_tokens:
            raise ValueError("input token count differs from consumed token IDs")
        if len(self.generation.output_token_ids) != self.tokens.output_tokens:
            raise ValueError("output token count differs from generated token IDs")
        return self


class BaselineSummary(FrozenModel):
    model: ModelIdentity
    interactions: int = Field(ge=0)
    failures: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    mean_input_tokens: float = Field(ge=0)
    mean_output_tokens: float = Field(ge=0)
    mean_latency_ms: float = Field(ge=0)
    generated_at: datetime = Field(default_factory=utc_now)
