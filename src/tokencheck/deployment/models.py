from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from tokencheck.domain import ModelIdentity


class DeploymentModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DeploymentMode(StrEnum):
    SHADOW = "shadow"
    CANARY = "canary"
    ACTIVE = "active"
    ROLLBACK = "rollback"


class ModelArtifact(DeploymentModel):
    path: str
    sha256: str
    size_bytes: int = Field(ge=0)


class CandidateManifest(DeploymentModel):
    candidate_id: str
    model: ModelIdentity
    artifacts: tuple[ModelArtifact, ...]
    run_manifest_hash: str
    evaluation_report_hash: str
    promotion_decision_hash: str
    environment_hash: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ActivationRecord(DeploymentModel):
    activation_id: str
    candidate_id: str
    previous_candidate_id: str | None = None
    mode: DeploymentMode
    approved_by: str
    reason: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
