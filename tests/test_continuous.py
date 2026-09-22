from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tokencheck.continuous.cycle import LearningCycleRegistry
from tokencheck.continuous.drift import evaluator_drift
from tokencheck.continuous.models import CalibrationSnapshot, CycleStage, SelectionCandidate
from tokencheck.continuous.selection import AuditSelectionPolicy


def candidate(identifier: str, source: str, age_hours: int, risk: float) -> SelectionCandidate:
    return SelectionCandidate(
        record_id=identifier, source=source, generator="model", created_at=datetime.now(UTC) - timedelta(hours=age_hours),
        evaluator_disagreement=0.5, evaluator_confidence=0.5,
        hallucination_probability=0.5, novelty=0.5, risk=risk,
    )


def test_selection_enforces_delay_and_source_caps() -> None:
    policy = AuditSelectionPolicy(minimum_age=timedelta(hours=24), max_per_source=1)
    selected = policy.select(
        (candidate("old-high", "a", 48, 1), candidate("old-low", "a", 48, 0),
         candidate("new", "b", 1, 1)),
        limit=3,
    )
    assert [item.record_id for item in selected] == ["old-high"]


def test_cycle_rejects_skipped_stages_and_requires_evidence(tmp_path: Path) -> None:
    registry = LearningCycleRegistry(tmp_path / "cycles")
    registry.create("cycle-1", "operator", "start research batch")
    with pytest.raises(ValueError, match="invalid transition"):
        registry.advance("cycle-1", CycleStage.TRAINED, "operator", "skip", {})
    with pytest.raises(ValueError, match="missing transition evidence"):
        registry.advance("cycle-1", CycleStage.BATCH_SELECTED, "operator", "select", {})


def test_cycle_requires_explicit_approval_before_activation(tmp_path: Path) -> None:
    registry = LearningCycleRegistry(tmp_path / "cycles")
    registry.create("cycle", "operator", "start")
    transitions = (
        (CycleStage.BATCH_SELECTED, {"selection_manifest_hash": "a", "selected_records": 10}),
        (CycleStage.AUDITED, {"human_annotations": 10, "adjudication_complete": True}),
        (CycleStage.EVALUATORS_VALIDATED, {"calibration_snapshot_hash": "b", "drift_violations": []}),
        (CycleStage.DATASET_FROZEN, {"dataset_manifest_hash": "c"}),
        (CycleStage.TRAINED, {"training_run_manifest_hash": "d", "candidate_id": "candidate"}),
        (CycleStage.EVALUATED, {"evaluation_report_hash": "e", "promotion_approved": True}),
        (CycleStage.REPLAYED, {"replay_report_hash": "f", "protected_slices_passed": True}),
        (CycleStage.APPROVED, {"approved_by": "reviewer", "approval_record_hash": "g"}),
        (CycleStage.ACTIVATED, {"activation_id": "activation"}),
    )
    for stage, evidence in transitions:
        state = registry.advance("cycle", stage, "operator", f"advance to {stage.value}", evidence)
    assert state.stage == CycleStage.ACTIVATED
    assert len(registry.events("cycle")) == 10


def test_evaluator_drift_blocks_degraded_calibration() -> None:
    baseline = CalibrationSnapshot(
        evaluator_name="judge", evaluator_version="1", samples=100,
        brier_score=0.1, expected_calibration_error=0.05, human_agreement=0.8,
    )
    current = baseline.model_copy(update={"brier_score": 0.2, "human_agreement": 0.6})
    violations = evaluator_drift(baseline, current)
    assert "brier score increased beyond threshold" in violations
    assert "human agreement dropped beyond threshold" in violations
