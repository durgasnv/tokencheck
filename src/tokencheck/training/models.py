from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from tokencheck.domain import ModelIdentity


class TrainingModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TrainingMethod(StrEnum):
    SFT = "sft"
    DPO = "dpo"


class TrainingArtifact(TrainingModel):
    path: str
    sha256: str
    records: int = Field(ge=0)


class TrainingDatasetRelease(TrainingModel):
    name: str
    version: str
    source_manifest_hash: str
    m2_evidence_id: str
    m3_evidence_id: str
    sft: TrainingArtifact
    dpo: TrainingArtifact
    excluded_records: int = Field(ge=0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    manifest_hash: str


class TrainingRunConfig(TrainingModel):
    method: TrainingMethod
    base_model: ModelIdentity
    training_manifest_hash: str
    training_manifest_path: str
    output_dir: str
    local_model_path: str
    max_sequence_tokens: int = Field(gt=0)
    seed: int = 0
    use_lora: bool = True
    epochs: float = Field(default=1.0, gt=0)
    learning_rate: float = Field(default=0.0001, gt=0)
    per_device_batch_size: int = Field(default=1, gt=0)
    gradient_accumulation_steps: int = Field(default=1, gt=0)
    lora_rank: int = Field(default=16, gt=0)
    lora_alpha: int = Field(default=32, gt=0)
    lora_dropout: float = Field(default=0.05, ge=0, lt=1)
    dry_run: bool = True


class TrainingExecutionResult(TrainingModel):
    config_hash: str
    training_manifest_hash: str
    method: TrainingMethod
    model_revision: str
    output_dir: str
    metrics: dict[str, float]
    artifact_hashes: dict[str, str]
    network_required: bool = False
    completed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class MetricComparison(TrainingModel):
    metric: str
    incumbent: float
    candidate: float
    higher_is_better: bool = True
    protected: bool = False

    @property
    def delta(self) -> float:
        value = self.candidate - self.incumbent
        return value if self.higher_is_better else -value


class PromotionDecision(TrainingModel):
    approved: bool
    reasons: tuple[str, ...]
    comparisons: tuple[MetricComparison, ...]
    policy_version: str
