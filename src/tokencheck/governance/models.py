from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class GovernanceModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Milestone(StrEnum):
    M0 = "M0"
    M1 = "M1"
    M2 = "M2"
    M3 = "M3"
    M4 = "M4"
    M5 = "M5"
    M6 = "M6"


class GateStatus(StrEnum):
    PENDING = "pending"
    READY_FOR_APPROVAL = "ready_for_approval"
    APPROVED = "approved"


class GateEvidence(GovernanceModel):
    milestone: Milestone
    evidence_id: str
    artifact_hashes: dict[str, str]
    summary: str
    submitted_by: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("artifact_hashes")
    @classmethod
    def hashes_are_sha256(cls, hashes: dict[str, str]) -> dict[str, str]:
        if not hashes:
            raise ValueError("at least one evidence artifact is required")
        for name, digest in hashes.items():
            if not name.strip() or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("evidence artifacts require names and lowercase SHA-256 hashes")
        return hashes


class GateApproval(GovernanceModel):
    milestone: Milestone
    approval_id: str
    evidence_id: str
    role: str
    actor: str
    decision: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class GateReport(GovernanceModel):
    milestone: Milestone
    status: GateStatus
    evidence_id: str | None
    required_roles: tuple[str, ...]
    approved_roles: tuple[str, ...]
    missing_roles: tuple[str, ...]
