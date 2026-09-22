from pathlib import Path

import pytest

from tokencheck.governance.models import GateStatus, Milestone
from tokencheck.governance.registry import MilestoneRegistry


def test_milestone_requires_evidence_and_required_approvals(tmp_path: Path) -> None:
    registry = MilestoneRegistry(tmp_path / "gates")
    assert registry.report(Milestone.M0).status == GateStatus.PENDING
    artifact = tmp_path / "spec.md"
    artifact.write_text("approved specification", encoding="utf-8")
    evidence = registry.submit_evidence(
        Milestone.M0, (artifact,), "specification ready", "engineer"
    )
    assert registry.report(Milestone.M0).status == GateStatus.READY_FOR_APPROVAL
    registry.approve(
        Milestone.M0, evidence.evidence_id, "project_owner", "owner", "approved"
    )
    assert registry.report(Milestone.M0).status == GateStatus.APPROVED


def test_approval_cannot_reference_stale_evidence(tmp_path: Path) -> None:
    registry = MilestoneRegistry(tmp_path / "gates")
    artifact = tmp_path / "spec.md"
    artifact.write_text("v1", encoding="utf-8")
    old = registry.submit_evidence(Milestone.M0, (artifact,), "v1", "engineer")
    artifact.write_text("v2", encoding="utf-8")
    registry.submit_evidence(Milestone.M0, (artifact,), "v2", "engineer")
    with pytest.raises(ValueError, match="current evidence"):
        registry.approve(Milestone.M0, old.evidence_id, "project_owner", "owner", "approve")


def test_unrequired_role_cannot_approve(tmp_path: Path) -> None:
    registry = MilestoneRegistry(tmp_path / "gates")
    artifact = tmp_path / "spec.md"
    artifact.write_text("spec", encoding="utf-8")
    evidence = registry.submit_evidence(Milestone.M0, (artifact,), "ready", "engineer")
    with pytest.raises(ValueError, match="not required"):
        registry.approve(Milestone.M0, evidence.evidence_id, "model", "person", "approve")


def test_repeated_evidence_submission_preserves_historical_record(tmp_path: Path) -> None:
    registry = MilestoneRegistry(tmp_path / "gates")
    artifact = tmp_path / "spec.md"
    artifact.write_text("spec", encoding="utf-8")
    first = registry.submit_evidence(Milestone.M0, (artifact,), "ready", "engineer")
    second = registry.submit_evidence(Milestone.M0, (artifact,), "ready", "engineer")
    assert second == first
