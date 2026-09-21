import json
from pathlib import Path

import pytest

from tokencheck.datasets.builder import DatasetBuilder
from tokencheck.datasets.models import DatasetRecord
from tokencheck.datasets.synthetic import generate_corruptions
from tokencheck.domain import TrainingEligibility
from tokencheck.hashing import sha256_bytes


def record(identifier: str, group: str, response: str = "There are 2 items.") -> DatasetRecord:
    return DatasetRecord(
        record_id=identifier, source="fixture", source_version="1",
        source_record_id=identifier, source_group=group, license="CC0-1.0",
        task="qa", prompt=f"prompt {identifier}", response=response,
        training_eligibility=TrainingEligibility.GOLD,
    )


def test_provenance_is_required() -> None:
    with pytest.raises(ValueError, match="provenance"):
        record("one", "")


def test_builder_deduplicates_and_isolates_groups(tmp_path: Path) -> None:
    first = record("one", "shared")
    duplicate = record("duplicate", "other").model_copy(
        update={"prompt": first.prompt, "response": first.response}
    )
    second = record("two", "shared", "Different answer.")
    release = DatasetBuilder().build(
        (first, duplicate, second), tmp_path / "release", "fixture", "1"
    )
    assert release.accepted_records == 2
    assert release.duplicate_records == 1
    assert len([item for item in release.splits.values() if item.records]) == 1
    for artifact in release.splits.values():
        payload = (tmp_path / "release" / artifact.path).read_bytes()
        assert sha256_bytes(payload) == artifact.sha256


def test_synthetic_corruptions_are_explicit() -> None:
    variants = generate_corruptions(record("one", "group"))
    assert {item.corruption_type for item in variants} == {
        "quantity_swap", "negation_insertion",
    }
    assert all(item.synthetic and item.parent_record_id == "one" for item in variants)


def test_local_jsonl_import_reports_bad_lines(tmp_path: Path) -> None:
    source = tmp_path / "bad.jsonl"
    source.write_text(json.dumps({"record_id": "missing-fields"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        DatasetBuilder().load_jsonl(source)
