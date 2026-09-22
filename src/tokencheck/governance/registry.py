from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from tokencheck.governance.models import (
    GateApproval,
    GateEvidence,
    GateReport,
    GateStatus,
    Milestone,
)
from tokencheck.hashing import sha256_bytes, sha256_json


DEFAULT_ROLES: dict[Milestone, tuple[str, ...]] = {
    Milestone.M0: ("project_owner",),
    Milestone.M1: ("engineering_reviewer",),
    Milestone.M2: ("evaluation_reviewer", "human_annotation_lead"),
    Milestone.M3: ("data_reviewer",),
    Milestone.M4: ("model_reviewer",),
    Milestone.M5: ("deployment_reviewer",),
    Milestone.M6: ("project_owner", "safety_reviewer"),
}


class MilestoneRegistry:
    """Local immutable evidence and approvals; it never self-approves a gate."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def submit_evidence(
        self,
        milestone: Milestone,
        artifact_paths: tuple[Path, ...],
        summary: str,
        submitted_by: str,
    ) -> GateEvidence:
        if not summary.strip() or not submitted_by.strip():
            raise ValueError("evidence summary and submitter are required")
        hashes: dict[str, str] = {}
        for path in artifact_paths:
            resolved = path.resolve()
            if not resolved.is_file():
                raise FileNotFoundError(f"evidence artifact not found: {resolved}")
            hashes[str(resolved)] = sha256_bytes(resolved.read_bytes())
        body = {
            "milestone": milestone.value,
            "artifact_hashes": hashes,
            "summary": summary,
            "submitted_by": submitted_by,
        }
        evidence = GateEvidence(
            milestone=milestone,
            evidence_id=sha256_json(body),
            artifact_hashes=hashes,
            summary=summary,
            submitted_by=submitted_by,
        )
        directory = self._directory(milestone)
        directory.mkdir(parents=True, exist_ok=True)
        historical = directory / f"evidence-{evidence.evidence_id}.json"
        if historical.exists():
            evidence = GateEvidence.model_validate_json(historical.read_text(encoding="utf-8"))
        else:
            self._atomic_write(
                historical, evidence.model_dump_json(indent=2).encode() + b"\n"
            )
        self._atomic_write(
            directory / "current-evidence.json",
            evidence.model_dump_json(indent=2).encode() + b"\n",
        )
        return evidence

    def approve(
        self,
        milestone: Milestone,
        evidence_id: str,
        role: str,
        actor: str,
        decision: str,
    ) -> GateApproval:
        evidence = self.current_evidence(milestone)
        if evidence is None or evidence.evidence_id != evidence_id:
            raise ValueError("approval must reference the current evidence")
        if role not in DEFAULT_ROLES[milestone]:
            raise ValueError(f"role is not required for {milestone.value}: {role}")
        if not actor.strip() or not decision.strip():
            raise ValueError("approval actor and decision are required")
        approval = GateApproval(
            milestone=milestone,
            approval_id=str(uuid4()),
            evidence_id=evidence_id,
            role=role,
            actor=actor,
            decision=decision,
        )
        approvals = self._directory(milestone) / "approvals"
        approvals.mkdir(parents=True, exist_ok=True)
        target = approvals / f"{evidence_id}-{role}.json"
        if target.exists():
            raise ValueError(f"role already approved current evidence: {role}")
        self._atomic_write(target, approval.model_dump_json(indent=2).encode() + b"\n")
        return approval

    def report(self, milestone: Milestone) -> GateReport:
        evidence = self.current_evidence(milestone)
        required = DEFAULT_ROLES[milestone]
        if evidence is None:
            return GateReport(
                milestone=milestone,
                status=GateStatus.PENDING,
                evidence_id=None,
                required_roles=required,
                approved_roles=(),
                missing_roles=required,
            )
        approvals = self._approvals(milestone, evidence.evidence_id)
        approved = tuple(sorted({approval.role for approval in approvals}))
        missing = tuple(role for role in required if role not in approved)
        return GateReport(
            milestone=milestone,
            status=GateStatus.APPROVED if not missing else GateStatus.READY_FOR_APPROVAL,
            evidence_id=evidence.evidence_id,
            required_roles=required,
            approved_roles=approved,
            missing_roles=missing,
        )

    def current_evidence(self, milestone: Milestone) -> GateEvidence | None:
        path = self._directory(milestone) / "current-evidence.json"
        return GateEvidence.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None

    def _approvals(self, milestone: Milestone, evidence_id: str) -> tuple[GateApproval, ...]:
        directory = self._directory(milestone) / "approvals"
        if not directory.exists():
            return ()
        return tuple(
            GateApproval.model_validate_json(path.read_text(encoding="utf-8"))
            for path in sorted(directory.glob(f"{evidence_id}-*.json"))
        )

    def _directory(self, milestone: Milestone) -> Path:
        return self.root / milestone.value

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
