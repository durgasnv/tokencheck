from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tokencheck.domain import ClaimLabel


class AnnotationModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class HumanClaimAnnotation(AnnotationModel):
    annotation_id: UUID = Field(default_factory=uuid4)
    sample_id: str
    claim_id: str
    annotator_id: str
    label: ClaimLabel
    evidence_ids: tuple[str, ...] = ()
    confidence: float = Field(ge=0, le=1)
    notes: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AdjudicatedClaim(AnnotationModel):
    adjudication_id: UUID = Field(default_factory=uuid4)
    sample_id: str
    claim_id: str
    source_annotation_ids: tuple[UUID, ...]
    final_label: ClaimLabel
    evidence_ids: tuple[str, ...]
    adjudicator_id: str
    rationale: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def has_independent_sources(self) -> "AdjudicatedClaim":
        if len(set(self.source_annotation_ids)) < 2:
            raise ValueError("adjudication requires at least two source annotations")
        if not self.adjudicator_id.strip() or not self.rationale.strip():
            raise ValueError("adjudicator and rationale are required")
        return self


class AgreementReport(AnnotationModel):
    paired_claims: int = Field(ge=0)
    observed_agreement: float = Field(ge=0, le=1)
    cohens_kappa: float = Field(ge=-1, le=1)
    unpaired_annotations: int = Field(ge=0)


class EvaluatorPrediction(AnnotationModel):
    claim_id: str
    hallucination_probability: float = Field(ge=0, le=1)


class CalibrationGateConfig(AnnotationModel):
    minimum_samples: int = Field(default=100, gt=0)
    maximum_brier_score: float = Field(default=0.2, ge=0, le=1)
    maximum_ece: float = Field(default=0.1, ge=0, le=1)
    minimum_human_kappa: float = Field(default=0.6, ge=-1, le=1)
    positive_labels: tuple[ClaimLabel, ...] = (
        ClaimLabel.CONTRADICTED,
        ClaimLabel.NOT_ENOUGH_INFORMATION,
    )


class CalibrationGateReport(AnnotationModel):
    samples: int = Field(ge=0)
    brier_score: float = Field(ge=0, le=1)
    expected_calibration_error: float = Field(ge=0, le=1)
    human_kappa: float = Field(ge=-1, le=1)
    passed: bool
    failures: tuple[str, ...]
