from __future__ import annotations

from datetime import UTC, datetime
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tokencheck.domain import TrainingEligibility


class DatasetModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DatasetRecord(DatasetModel):
    record_id: str
    source: str
    source_version: str
    source_record_id: str
    source_group: str
    license: str
    task: str
    language: str = "en"
    prompt: str
    response: str
    reference_answer: str | None = None
    evidence: tuple[str, ...] = ()
    evaluation_id: str | None = None
    training_eligibility: TrainingEligibility = TrainingEligibility.ANALYSIS_ONLY
    qualification_id: str | None = None
    qualification_source: Literal[
        "human_adjudication", "calibrated_evaluator_consensus"
    ] | None = None
    synthetic: bool = False
    corruption_type: str | None = None
    parent_record_id: str | None = None

    @model_validator(mode="after")
    def provenance_is_complete(self) -> "DatasetRecord":
        required = {
            "record_id": self.record_id, "source": self.source,
            "source_version": self.source_version, "source_record_id": self.source_record_id,
            "source_group": self.source_group, "license": self.license, "task": self.task,
        }
        missing = [name for name, value in required.items() if not value.strip()]
        if missing:
            raise ValueError(f"missing provenance values: {', '.join(missing)}")
        if self.synthetic and not (self.corruption_type and self.parent_record_id):
            raise ValueError("synthetic records require corruption type and parent record")
        expected_source = {
            TrainingEligibility.GOLD: "human_adjudication",
            TrainingEligibility.SILVER: "calibrated_evaluator_consensus",
        }.get(self.training_eligibility)
        if expected_source is not None:
            if not self.qualification_id or self.qualification_source != expected_source:
                raise ValueError(
                    f"{self.training_eligibility.value} records require an {expected_source} "
                    "qualification"
                )
            if re.fullmatch(r"[0-9a-f]{64}", self.qualification_id) is None:
                raise ValueError("qualification ID must be a lowercase SHA-256 digest")
        elif self.qualification_id is not None or self.qualification_source is not None:
            raise ValueError("only gold or silver records may carry training qualification")
        return self


class ArtifactManifest(DatasetModel):
    path: str
    sha256: str
    records: int = Field(ge=0)


class DatasetRelease(DatasetModel):
    schema_version: str = "1.0.0"
    name: str
    version: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    input_records: int = Field(ge=0)
    accepted_records: int = Field(ge=0)
    duplicate_records: int = Field(ge=0)
    capped_records: int = Field(ge=0)
    source_counts: dict[str, int]
    eligibility_counts: dict[str, int]
    splits: dict[Literal["train", "validation", "test"], ArtifactManifest]
    manifest_hash: str
