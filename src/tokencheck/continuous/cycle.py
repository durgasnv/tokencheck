from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from tokencheck.continuous.models import CycleEvent, CycleStage, CycleState


_NEXT = {
    CycleStage.CREATED: CycleStage.BATCH_SELECTED,
    CycleStage.BATCH_SELECTED: CycleStage.AUDITED,
    CycleStage.AUDITED: CycleStage.EVALUATORS_VALIDATED,
    CycleStage.EVALUATORS_VALIDATED: CycleStage.DATASET_FROZEN,
    CycleStage.DATASET_FROZEN: CycleStage.TRAINED,
    CycleStage.TRAINED: CycleStage.EVALUATED,
    CycleStage.EVALUATED: CycleStage.REPLAYED,
    CycleStage.REPLAYED: CycleStage.APPROVED,
    CycleStage.APPROVED: CycleStage.ACTIVATED,
    CycleStage.ACTIVATED: CycleStage.ROLLED_BACK,
}

_REQUIRED_EVIDENCE = {
    CycleStage.BATCH_SELECTED: ("selection_manifest_hash", "selected_records"),
    CycleStage.AUDITED: ("human_annotations", "adjudication_complete"),
    CycleStage.EVALUATORS_VALIDATED: ("calibration_snapshot_hash", "drift_violations"),
    CycleStage.DATASET_FROZEN: ("dataset_manifest_hash",),
    CycleStage.TRAINED: ("training_run_manifest_hash", "candidate_id"),
    CycleStage.EVALUATED: ("evaluation_report_hash", "promotion_approved"),
    CycleStage.REPLAYED: ("replay_report_hash", "protected_slices_passed"),
    CycleStage.APPROVED: ("approved_by", "approval_record_hash"),
    CycleStage.ACTIVATED: ("activation_id",),
    CycleStage.ROLLED_BACK: ("rollback_activation_id", "approved_by"),
    CycleStage.STOPPED: ("stop_reason",),
}


class LearningCycleRegistry:
    """Append-only state machine; no stage can trigger training or activation itself."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def create(self, cycle_id: str, actor: str, reason: str) -> CycleState:
        if self._cycle_dir(cycle_id).exists():
            raise ValueError(f"cycle already exists: {cycle_id}")
        if not actor.strip() or not reason.strip():
            raise ValueError("actor and reason are required")
        directory = self._cycle_dir(cycle_id)
        (directory / "events").mkdir(parents=True)
        event = CycleEvent(
            event_id=str(uuid4()), cycle_id=cycle_id, from_stage=None,
            to_stage=CycleStage.CREATED, actor=actor, reason=reason,
        )
        self._write_event(directory, event)
        state = CycleState(
            cycle_id=cycle_id, stage=CycleStage.CREATED,
            created_at=event.created_at, updated_at=event.created_at,
            last_event_id=event.event_id,
        )
        self._write_state(directory, state)
        return state

    def advance(
        self,
        cycle_id: str,
        to_stage: CycleStage,
        actor: str,
        reason: str,
        evidence: dict[str, object],
    ) -> CycleState:
        state = self.load(cycle_id)
        if state.stage in {CycleStage.STOPPED, CycleStage.ROLLED_BACK}:
            raise ValueError(f"cycle is terminal: {state.stage.value}")
        expected = _NEXT.get(state.stage)
        if to_stage == CycleStage.STOPPED:
            pass
        elif to_stage != expected:
            raise ValueError(
                f"invalid transition {state.stage.value} -> {to_stage.value}; "
                f"expected {expected.value if expected else 'none'}"
            )
        self._validate_evidence(to_stage, evidence)
        if to_stage == CycleStage.EVALUATORS_VALIDATED and evidence["drift_violations"]:
            raise ValueError("evaluator drift violations must be resolved before validation")
        if to_stage == CycleStage.EVALUATED and evidence["promotion_approved"] is not True:
            raise ValueError("candidate promotion policy did not approve evaluation")
        if to_stage == CycleStage.REPLAYED and evidence["protected_slices_passed"] is not True:
            raise ValueError("protected replay slices did not pass")
        if not actor.strip() or not reason.strip():
            raise ValueError("actor and reason are required")
        event = CycleEvent(
            event_id=str(uuid4()), cycle_id=cycle_id, from_stage=state.stage,
            to_stage=to_stage, actor=actor, reason=reason, evidence=evidence,
        )
        directory = self._cycle_dir(cycle_id)
        self._write_event(directory, event)
        updated = CycleState(
            cycle_id=cycle_id, stage=to_stage, created_at=state.created_at,
            updated_at=event.created_at, last_event_id=event.event_id,
        )
        self._write_state(directory, updated)
        return updated

    def load(self, cycle_id: str) -> CycleState:
        return CycleState.model_validate_json(
            (self._cycle_dir(cycle_id) / "state.json").read_text(encoding="utf-8")
        )

    def events(self, cycle_id: str) -> tuple[CycleEvent, ...]:
        directory = self._cycle_dir(cycle_id) / "events"
        return tuple(
            CycleEvent.model_validate_json(path.read_text(encoding="utf-8"))
            for path in sorted(directory.glob("*.json"))
        )

    def _cycle_dir(self, cycle_id: str) -> Path:
        if not cycle_id.strip() or any(character in cycle_id for character in "/\\"):
            raise ValueError("cycle ID must be a non-empty path-safe name")
        return self.root / cycle_id

    @staticmethod
    def _validate_evidence(stage: CycleStage, evidence: dict[str, object]) -> None:
        missing = [key for key in _REQUIRED_EVIDENCE.get(stage, ()) if key not in evidence]
        if missing:
            raise ValueError(f"missing transition evidence: {', '.join(missing)}")

    def _write_event(self, directory: Path, event: CycleEvent) -> None:
        target = directory / "events" / f"{event.created_at.strftime('%Y%m%dT%H%M%S%f')}-{event.event_id}.json"
        self._atomic_write(target, event.model_dump_json(indent=2).encode() + b"\n")

    def _write_state(self, directory: Path, state: CycleState) -> None:
        self._atomic_write(directory / "state.json", state.model_dump_json(indent=2).encode() + b"\n")

    @staticmethod
    def _atomic_write(target: Path, payload: bytes) -> None:
        with NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_path = Path(temporary.name)
        try:
            os.replace(temporary_path, target)
        finally:
            temporary_path.unlink(missing_ok=True)
