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
    dry_run: bool = True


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
