from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from tokencheck.deployment.models import (
    ActivationRecord,
    CandidateManifest,
    DeploymentMode,
    ModelArtifact,
)
from tokencheck.domain import ModelIdentity
from tokencheck.hashing import sha256_bytes


class LocalDeploymentRegistry:
    """Local candidate registry with verified, atomic activation and rollback."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.candidates = self.root / "candidates"
        self.events = self.root / "events"
        self.candidates.mkdir(parents=True, exist_ok=True)
        self.events.mkdir(parents=True, exist_ok=True)
        self.active_path = self.root / "active.json"

    def register(
        self,
        candidate_id: str,
        model: ModelIdentity,
        artifact_paths: tuple[Path, ...],
        run_manifest_hash: str,
        evaluation_report_hash: str,
        promotion_decision_hash: str,
        environment_hash: str,
    ) -> CandidateManifest:
        self._validate_candidate_id(candidate_id)
        if not artifact_paths:
            raise ValueError("candidate ID and at least one artifact are required")
        artifacts = tuple(self._artifact(path) for path in artifact_paths)
        manifest = CandidateManifest(
            candidate_id=candidate_id,
            model=model,
            artifacts=artifacts,
            run_manifest_hash=run_manifest_hash,
            evaluation_report_hash=evaluation_report_hash,
            promotion_decision_hash=promotion_decision_hash,
            environment_hash=environment_hash,
        )
        target = self.candidates / f"{candidate_id}.json"
        payload = manifest.model_dump_json(indent=2).encode() + b"\n"
        if target.exists() and target.read_bytes() != payload:
            raise ValueError(f"candidate already registered with different content: {candidate_id}")
        if not target.exists():
            self._atomic_write(target, payload)
        return manifest

    def load(self, candidate_id: str) -> CandidateManifest:
        self._validate_candidate_id(candidate_id)
        return CandidateManifest.model_validate_json(
            (self.candidates / f"{candidate_id}.json").read_text(encoding="utf-8")
        )

    def verify(self, candidate_id: str) -> bool:
        manifest = self.load(candidate_id)
        return all(
            Path(artifact.path).is_file()
            and Path(artifact.path).stat().st_size == artifact.size_bytes
            and sha256_bytes(Path(artifact.path).read_bytes()) == artifact.sha256
            for artifact in manifest.artifacts
        )

    def activate(
        self,
        candidate_id: str,
        approved_by: str,
        reason: str,
        mode: DeploymentMode = DeploymentMode.ACTIVE,
    ) -> ActivationRecord:
        if not approved_by.strip() or not reason.strip():
            raise ValueError("explicit approver and reason are required")
        if mode not in {DeploymentMode.CANARY, DeploymentMode.ACTIVE}:
            raise ValueError("activate supports canary or active mode")
        if not self.verify(candidate_id):
            raise RuntimeError("candidate artifact verification failed")
        previous = self.current_candidate_id()
        record = ActivationRecord(
            activation_id=str(uuid4()),
            candidate_id=candidate_id,
            previous_candidate_id=previous,
            mode=mode,
            approved_by=approved_by,
            reason=reason,
        )
        self._record(record)
        if mode == DeploymentMode.ACTIVE:
            self._atomic_write(self.active_path, record.model_dump_json(indent=2).encode() + b"\n")
        return record

    def rollback(self, approved_by: str, reason: str) -> ActivationRecord:
        if not self.active_path.exists():
            raise ValueError("there is no active candidate to roll back")
        active = ActivationRecord.model_validate_json(self.active_path.read_text(encoding="utf-8"))
        if active.previous_candidate_id is None:
            raise ValueError("active candidate has no rollback target")
        if not self.verify(active.previous_candidate_id):
            raise RuntimeError("rollback target verification failed")
        record = ActivationRecord(
            activation_id=str(uuid4()),
            candidate_id=active.previous_candidate_id,
            previous_candidate_id=active.candidate_id,
            mode=DeploymentMode.ROLLBACK,
            approved_by=approved_by,
            reason=reason,
        )
        self._record(record)
        self._atomic_write(self.active_path, record.model_dump_json(indent=2).encode() + b"\n")
        return record

    def current_candidate_id(self) -> str | None:
        if not self.active_path.exists():
            return None
        return ActivationRecord.model_validate_json(
            self.active_path.read_text(encoding="utf-8")
        ).candidate_id

    @staticmethod
    def _validate_candidate_id(candidate_id: str) -> None:
        if (
            not candidate_id.strip()
            or candidate_id in {".", ".."}
            or any(character in candidate_id for character in "/\\")
        ):
            raise ValueError("candidate ID must be a non-empty path-safe name")

    def _record(self, record: ActivationRecord) -> None:
        target = self.events / f"{record.created_at.strftime('%Y%m%dT%H%M%S%f')}-{record.activation_id}.json"
        self._atomic_write(target, record.model_dump_json(indent=2).encode() + b"\n")

    @staticmethod
    def _artifact(path: Path) -> ModelArtifact:
        resolved = path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"candidate artifact not found: {resolved}")
        payload = resolved.read_bytes()
        return ModelArtifact(path=str(resolved), sha256=sha256_bytes(payload), size_bytes=len(payload))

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
