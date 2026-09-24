import json
from pathlib import Path

import pytest

from tokencheck.datasets.builder import DatasetBuilder
from tokencheck.datasets.models import DatasetRecord
from tokencheck.datasets.synthetic import generate_corruptions
from tokencheck.domain import ModelIdentity, TrainingEligibility
from tokencheck.governance.models import Milestone
from tokencheck.governance.registry import MilestoneRegistry
from tokencheck.hashing import sha256_bytes
from tokencheck.training.builder import TrainingDatasetBuilder
from tokencheck.training.models import MetricComparison, TrainingMethod, TrainingRunConfig
from tokencheck.training.promotion import PromotionPolicy
from tokencheck.training.runner import execute_training, validate_dry_run


def record(qualification_id: str = "a" * 64) -> DatasetRecord:
    return DatasetRecord(
        record_id="trusted", source="fixture", source_version="1", source_record_id="trusted",
        source_group="group", license="CC0-1.0", task="qa", prompt="What?",
        response="There are 2 items.", training_eligibility=TrainingEligibility.GOLD,
        qualification_id=qualification_id,
        qualification_source="human_adjudication",
    )


def approve_training_gates(
    tmp_path: Path, dataset_manifest: Path, qualification_artifact: Path
) -> MilestoneRegistry:
    registry = MilestoneRegistry(tmp_path / "milestones")
    m2 = registry.submit_evidence(
        Milestone.M2, (qualification_artifact,), "calibration passed", "evaluation-team"
    )
    registry.approve(Milestone.M2, m2.evidence_id, "evaluation_reviewer", "reviewer", "approved")
    registry.approve(Milestone.M2, m2.evidence_id, "human_annotation_lead", "lead", "approved")
    m3 = registry.submit_evidence(
        Milestone.M3, (dataset_manifest,), "dataset passed", "data-team"
    )
    registry.approve(Milestone.M3, m3.evidence_id, "data_reviewer", "reviewer", "approved")
    return registry


def test_training_exports_only_qualified_records(tmp_path: Path) -> None:
    qualification = tmp_path / "qualification.json"
    qualification.write_text("qualified", encoding="utf-8")
    parent = record(sha256_bytes(qualification.read_bytes()))
    synthetic = generate_corruptions(parent)
    release_dir = tmp_path / "data"
    release = DatasetBuilder().build((parent, *synthetic), release_dir, "fixture", "1")
    manifest = release_dir / "manifest.json"
    registry = approve_training_gates(tmp_path, manifest, qualification)
    training = TrainingDatasetBuilder().build(
        release, release_dir, manifest, registry,
        tmp_path / "training", "fixture-train", "1"
    )
    assert training.sft.records == 1
    assert training.dpo.records == len(synthetic)
    assert (tmp_path / "training" / "training-manifest.json").is_file()
    sft_row = json.loads((tmp_path / "training" / training.sft.path).read_text(encoding="utf-8"))
    assert sft_row["prompt"] == [{"role": "user", "content": "What?"}]
    assert sft_row["completion"] == [
        {"role": "assistant", "content": "There are 2 items."}
    ]
    assert "messages" not in sft_row


def test_training_rejects_dataset_artifact_tampering(tmp_path: Path) -> None:
    parent = record()
    release_dir = tmp_path / "data"
    release = DatasetBuilder().build((parent,), release_dir, "fixture", "1")
    qualification = tmp_path / "qualification.json"
    qualification.write_text("qualified", encoding="utf-8")
    registry = approve_training_gates(tmp_path, release_dir / "manifest.json", qualification)
    populated = next(artifact for artifact in release.splits.values() if artifact.records)
    (release_dir / populated.path).write_text("tampered\n", encoding="utf-8")

    with pytest.raises(ValueError, match="checksum mismatch"):
        TrainingDatasetBuilder().build(
            release, release_dir, release_dir / "manifest.json", registry,
            tmp_path / "training", "fixture-train", "1"
        )


def test_training_rejects_tampered_dataset_manifest(tmp_path: Path) -> None:
    parent = record()
    release_dir = tmp_path / "data"
    release = DatasetBuilder().build((parent,), release_dir, "fixture", "1")
    qualification = tmp_path / "qualification.json"
    qualification.write_text("qualified", encoding="utf-8")
    registry = approve_training_gates(tmp_path, release_dir / "manifest.json", qualification)
    tampered = release.model_copy(update={"accepted_records": 2})

    with pytest.raises(ValueError, match="manifest hash"):
        TrainingDatasetBuilder().build(
            tampered, release_dir, release_dir / "manifest.json", registry,
            tmp_path / "training", "fixture-train", "1"
        )


def test_training_requires_approved_milestones(tmp_path: Path) -> None:
    release_dir = tmp_path / "data"
    release = DatasetBuilder().build((record(),), release_dir, "fixture", "1")

    with pytest.raises(ValueError, match="M2 must be approved"):
        TrainingDatasetBuilder().build(
            release, release_dir, release_dir / "manifest.json",
            MilestoneRegistry(tmp_path / "milestones"),
            tmp_path / "training", "fixture-train", "1",
        )


def test_training_requires_qualification_in_m2_evidence(tmp_path: Path) -> None:
    release_dir = tmp_path / "data"
    release = DatasetBuilder().build((record(),), release_dir, "fixture", "1")
    qualification = tmp_path / "different-qualification.json"
    qualification.write_text("different", encoding="utf-8")
    registry = approve_training_gates(
        tmp_path, release_dir / "manifest.json", qualification
    )

    with pytest.raises(ValueError, match="absent from approved M2 evidence"):
        TrainingDatasetBuilder().build(
            release, release_dir, release_dir / "manifest.json", registry,
            tmp_path / "training", "fixture-train", "1",
        )


def test_promotion_rejects_protected_regression() -> None:
    decision = PromotionPolicy().decide(
        (
            MetricComparison(metric="quality", incumbent=0.7, candidate=0.8),
            MetricComparison(metric="hallucination", incumbent=0.1, candidate=0.2,
                             higher_is_better=False, protected=True),
        ),
        primary_metric="quality",
    )
    assert not decision.approved
    assert "protected metric regressed" in decision.reasons[0]


def test_dry_run_requires_local_model(tmp_path: Path) -> None:
    identity = ModelIdentity(name="x", revision="1", runtime="local", runtime_version="1")
    config = TrainingRunConfig(
        method=TrainingMethod.SFT, base_model=identity, training_manifest_hash="a" * 64,
        training_manifest_path=str(tmp_path / "missing-manifest.json"),
        output_dir=str(tmp_path / "out"), local_model_path=str(tmp_path / "missing"),
        max_sequence_tokens=512,
    )
    with pytest.raises(FileNotFoundError):
        validate_dry_run(config)


def test_dry_run_verifies_training_manifest_and_artifact(tmp_path: Path) -> None:
    qualification = tmp_path / "qualification.json"
    qualification.write_text("qualified", encoding="utf-8")
    parent = record(sha256_bytes(qualification.read_bytes()))
    release_dir = tmp_path / "data"
    release = DatasetBuilder().build((parent,), release_dir, "fixture", "1")
    registry = approve_training_gates(
        tmp_path, release_dir / "manifest.json", qualification
    )
    training_dir = tmp_path / "training-data"
    training = TrainingDatasetBuilder().build(
        release, release_dir, release_dir / "manifest.json", registry,
        training_dir, "fixture-train", "1",
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    config = TrainingRunConfig(
        method=TrainingMethod.SFT,
        base_model=ModelIdentity(name="x", revision="1", runtime="local", runtime_version="1"),
        training_manifest_hash=training.manifest_hash,
        training_manifest_path=str(training_dir / "training-manifest.json"),
        output_dir=str(tmp_path / "output"),
        local_model_path=str(model_dir),
        max_sequence_tokens=512,
    )

    report = validate_dry_run(config)

    assert report["training_records"] == 1
    assert report["training_manifest_hash"] == training.manifest_hash


def test_dry_run_rejects_training_artifact_tampering(tmp_path: Path) -> None:
    qualification = tmp_path / "qualification.json"
    qualification.write_text("qualified", encoding="utf-8")
    parent = record(sha256_bytes(qualification.read_bytes()))
    release_dir = tmp_path / "data"
    release = DatasetBuilder().build((parent,), release_dir, "fixture", "1")
    registry = approve_training_gates(
        tmp_path, release_dir / "manifest.json", qualification
    )
    training_dir = tmp_path / "training-data"
    training = TrainingDatasetBuilder().build(
        release, release_dir, release_dir / "manifest.json", registry,
        training_dir, "fixture-train", "1",
    )
    (training_dir / training.sft.path).write_text("tampered\n", encoding="utf-8")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    config = TrainingRunConfig(
        method=TrainingMethod.SFT,
        base_model=ModelIdentity(name="x", revision="1", runtime="local", runtime_version="1"),
        training_manifest_hash=training.manifest_hash,
        training_manifest_path=str(training_dir / "training-manifest.json"),
        output_dir=str(tmp_path / "output"),
        local_model_path=str(model_dir),
        max_sequence_tokens=512,
    )

    with pytest.raises(ValueError, match="artifact checksum"):
        validate_dry_run(config)


def test_training_extra_declares_all_dry_run_dependencies() -> None:
    pyproject = Path("pyproject.toml").read_text(encoding="utf-8")
    for dependency in ("torch", "transformers", "datasets", "accelerate", "peft", "trl"):
        assert f'"{dependency}>=' in pyproject


def test_execute_training_uses_offline_staging_and_records_artifacts(
    tmp_path: Path,
) -> None:
    qualification = tmp_path / "qualification.json"
    qualification.write_text("qualified", encoding="utf-8")
    parent = record(sha256_bytes(qualification.read_bytes()))
    release_dir = tmp_path / "data"
    release = DatasetBuilder().build((parent,), release_dir, "fixture", "1")
    registry = approve_training_gates(
        tmp_path, release_dir / "manifest.json", qualification
    )
    training_dir = tmp_path / "training-data"
    training = TrainingDatasetBuilder().build(
        release, release_dir, release_dir / "manifest.json", registry,
        training_dir, "fixture-train", "1",
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    output_dir = tmp_path / "candidate"
    config = TrainingRunConfig(
        method=TrainingMethod.SFT,
        base_model=ModelIdentity(name="x", revision="1", runtime="local", runtime_version="1"),
        training_manifest_hash=training.manifest_hash,
        training_manifest_path=str(training_dir / "training-manifest.json"),
        output_dir=str(output_dir),
        local_model_path=str(model_dir),
        max_sequence_tokens=512,
        dry_run=False,
    )

    class FakeBackend:
        def train(self, config, artifact_path, output_dir):
            import os

            assert os.environ["HF_HUB_OFFLINE"] == "1"
            assert artifact_path == (training_dir / training.sft.path).resolve()
            (output_dir / "adapter.bin").write_bytes(b"adapter")
            return {"train_loss": 0.25}

    result = execute_training(config, backend=FakeBackend())

    assert result.metrics == {"train_loss": 0.25}
    assert result.artifact_hashes["adapter.bin"] == sha256_bytes(b"adapter")
    assert (output_dir / "training-result.json").is_file()
    assert not any(path.name.startswith(".candidate-") for path in tmp_path.iterdir())


def test_execute_training_requires_explicit_enablement(tmp_path: Path) -> None:
    identity = ModelIdentity(name="x", revision="1", runtime="local", runtime_version="1")
    config = TrainingRunConfig(
        method=TrainingMethod.SFT,
        base_model=identity,
        training_manifest_hash="a" * 64,
        training_manifest_path=str(tmp_path / "missing.json"),
        output_dir=str(tmp_path / "output"),
        local_model_path=str(tmp_path / "model"),
        max_sequence_tokens=512,
    )

    with pytest.raises(ValueError, match="dry_run"):
        execute_training(config)
