from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class ContinuousModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class CycleStage(StrEnum):
    CREATED = "created"
    BATCH_SELECTED = "batch_selected"
    AUDITED = "audited"
    EVALUATORS_VALIDATED = "evaluators_validated"
    DATASET_FROZEN = "dataset_frozen"
    TRAINED = "trained"
    EVALUATED = "evaluated"
    REPLAYED = "replayed"
    APPROVED = "approved"
    ACTIVATED = "activated"
    STOPPED = "stopped"
    ROLLED_BACK = "rolled_back"


class SelectionCandidate(ContinuousModel):
    record_id: str
    source: str
    generator: str
    created_at: datetime
    evaluator_disagreement: float = Field(ge=0, le=1)
    evaluator_confidence: float = Field(ge=0, le=1)
    hallucination_probability: float = Field(ge=0, le=1)
    novelty: float = Field(ge=0, le=1)
    risk: float = Field(ge=0, le=1)


class CalibrationSnapshot(ContinuousModel):
    evaluator_name: str
    evaluator_version: str
    samples: int = Field(gt=0)
    brier_score: float = Field(ge=0, le=1)
    expected_calibration_error: float = Field(ge=0, le=1)
    human_agreement: float = Field(ge=-1, le=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class CycleEvent(ContinuousModel):
    event_id: str
    cycle_id: str
    from_stage: CycleStage | None
    to_stage: CycleStage
    actor: str
    reason: str
    evidence: dict[str, object] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class CycleState(ContinuousModel):
    cycle_id: str
    stage: CycleStage
    created_at: datetime
    updated_at: datetime
    last_event_id: str
