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
    context_tokens: int = Field(default=0, ge=0)
    serialized_input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    tokens_per_second: float = Field(default=0.0, ge=0)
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


class FailureStage(StrEnum):
    TOKENIZATION = "tokenization"
    GENERATION = "generation"


class ClaimLabel(StrEnum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    NOT_ENOUGH_INFORMATION = "not_enough_information"
    NON_FACTUAL = "non_factual"


class TrainingEligibility(StrEnum):
    GOLD = "gold_eligible"
    SILVER = "silver_eligible"
    ANALYSIS_ONLY = "analysis_only"
    QUARANTINED = "quarantined"
    REJECTED = "rejected"


class EvidenceDocument(FrozenModel):
    evidence_id: str
    text: str
    source: str
    source_version: str
    authoritative: bool = False


class ClaimAssessment(FrozenModel):
    claim_id: UUID = Field(default_factory=uuid4)
    text: str
    response_start: int = Field(ge=0)
    response_end: int = Field(ge=0)
    label: ClaimLabel
    probabilities: dict[ClaimLabel, float]
    evidence_ids: tuple[str, ...] = ()
    detector_name: str
    detector_version: str
    explanation: str

    @model_validator(mode="after")
    def probabilities_are_valid(self) -> "ClaimAssessment":
        if self.response_end < self.response_start:
            raise ValueError("claim end must not precede start")
        if not self.probabilities:
            raise ValueError("claim probabilities are required")
        if any(value < 0 or value > 1 for value in self.probabilities.values()):
            raise ValueError("claim probabilities must be between zero and one")
        if abs(sum(self.probabilities.values()) - 1.0) > 1e-6:
            raise ValueError("claim probabilities must sum to one")
        return self


class QualityScores(FrozenModel):
    correctness: float = Field(ge=0, le=4)
    relevance: float = Field(ge=0, le=4)
    completeness: float = Field(ge=0, le=4)
    instruction_following: float = Field(ge=0, le=4)
    factual_support: float = Field(ge=0, le=4)
    style: float = Field(ge=0, le=4)
    appropriate_uncertainty: float = Field(ge=0, le=4)


class EvaluatorJudgment(FrozenModel):
    evaluator_name: str
    evaluator_family: str = Field(default="legacy-unverified", min_length=1)
    evaluator_version: str
    rubric_version: str
    scores: QualityScores
    hallucination_probability: float = Field(ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    feedback: str
    evidence_ids: tuple[str, ...] = ()
    abstained: bool = False
    abstention_reason: str | None = None


class EvaluationRecord(FrozenModel):
    evaluation_id: UUID = Field(default_factory=uuid4)
    interaction_id: UUID
    created_at: datetime = Field(default_factory=utc_now)
    evidence_artifact_sha256: str | None = None
    claims: tuple[ClaimAssessment, ...]
    judgments: tuple[EvaluatorJudgment, ...]
    consensus_scores: QualityScores
    hallucination_probability: float = Field(ge=0, le=1)
    disagreement: float = Field(ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    abstained: bool
    abstention_reason: str | None = None
    training_eligibility: TrainingEligibility
    policy_version: str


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


class FailedInteractionRecord(FrozenModel):
    schema_version: str = "1.0.0"
    failure_id: UUID = Field(default_factory=uuid4)
    client_request_id: str
    created_at: datetime = Field(default_factory=utc_now)
    status: Literal[WorkflowStatus.FAILED] = WorkflowStatus.FAILED
    stage: FailureStage
    messages: tuple[Message, ...]
    model: ModelIdentity
    parameters: GenerationParameters
    error_type: str
    error_message: str
    code_version: str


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
