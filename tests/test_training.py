from pathlib import Path

import pytest

from tokencheck.datasets.builder import DatasetBuilder
from tokencheck.datasets.models import DatasetRecord
from tokencheck.datasets.synthetic import generate_corruptions
from tokencheck.domain import ModelIdentity, TrainingEligibility
from tokencheck.training.builder import TrainingDatasetBuilder
from tokencheck.training.models import MetricComparison, TrainingMethod, TrainingRunConfig
from tokencheck.training.promotion import PromotionPolicy
from tokencheck.training.runner import validate_dry_run


def record() -> DatasetRecord:
    return DatasetRecord(
        record_id="trusted", source="fixture", source_version="1", source_record_id="trusted",
        source_group="group", license="CC0-1.0", task="qa", prompt="What?",
        response="There are 2 items.", training_eligibility=TrainingEligibility.GOLD,
        qualification_id="adjudication-trusted",
        qualification_source="human_adjudication",
    )


def test_training_exports_only_qualified_records(tmp_path: Path) -> None:
    parent = record()
    synthetic = generate_corruptions(parent)
    release = DatasetBuilder().build((parent, *synthetic), tmp_path / "data", "fixture", "1")
    training = TrainingDatasetBuilder().build(
        release, tmp_path / "data", tmp_path / "training", "fixture-train", "1"
    )
    assert training.sft.records == 1
    assert training.dpo.records == len(synthetic)
    assert (tmp_path / "training" / "training-manifest.json").is_file()


def test_training_rejects_dataset_artifact_tampering(tmp_path: Path) -> None:
    parent = record()
    release_dir = tmp_path / "data"
    release = DatasetBuilder().build((parent,), release_dir, "fixture", "1")
    populated = next(artifact for artifact in release.splits.values() if artifact.records)
    (release_dir / populated.path).write_text("tampered\n", encoding="utf-8")

    with pytest.raises(ValueError, match="checksum mismatch"):
        TrainingDatasetBuilder().build(
            release, release_dir, tmp_path / "training", "fixture-train", "1"
        )


def test_training_rejects_tampered_dataset_manifest(tmp_path: Path) -> None:
    parent = record()
    release_dir = tmp_path / "data"
    release = DatasetBuilder().build((parent,), release_dir, "fixture", "1")
    tampered = release.model_copy(update={"accepted_records": 2})

    with pytest.raises(ValueError, match="manifest hash"):
        TrainingDatasetBuilder().build(
            tampered, release_dir, tmp_path / "training", "fixture-train", "1"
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
        output_dir=str(tmp_path / "out"), local_model_path=str(tmp_path / "missing"),
        max_sequence_tokens=512,
    )
    with pytest.raises(FileNotFoundError):
        validate_dry_run(config)
