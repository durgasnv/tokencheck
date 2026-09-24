from __future__ import annotations

import json
from pathlib import Path

from tokencheck.datasets.builder import DatasetBuilder
from tokencheck.datasets.models import DatasetRecord, DatasetRelease
from tokencheck.domain import TrainingEligibility
from tokencheck.governance.models import GateStatus, Milestone
from tokencheck.governance.registry import MilestoneRegistry
from tokencheck.hashing import sha256_bytes, sha256_json
from tokencheck.training.models import TrainingArtifact, TrainingDatasetRelease


class TrainingDatasetBuilder:
    """Creates immutable SFT/DPO exports from already-qualified local records."""

    def __init__(self, max_completion_tokens: int = 2048) -> None:
        if max_completion_tokens <= 0:
            raise ValueError("max completion tokens must be positive")
        self.max_completion_tokens = max_completion_tokens

    def build(
        self,
        dataset_release: DatasetRelease,
        dataset_release_dir: Path,
        dataset_manifest_path: Path,
        milestone_registry: MilestoneRegistry,
        output_dir: Path,
        name: str,
        version: str,
    ) -> TrainingDatasetRelease:
        records = DatasetBuilder().verify_release(dataset_release, dataset_release_dir)
        m2_evidence_id, m3_evidence_id = self._validate_admission(
            records, dataset_manifest_path, milestone_registry
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        parents = {record.record_id: record for record in records if not record.synthetic}
        trusted = {
            TrainingEligibility.GOLD,
            TrainingEligibility.SILVER,
        }
        sft_rows: list[dict[str, object]] = []
        dpo_rows: list[dict[str, object]] = []
        excluded = 0
        for record in sorted(records, key=lambda item: item.record_id):
            if record.synthetic:
                parent = parents.get(record.parent_record_id or "")
                if parent is None or parent.training_eligibility not in trusted:
                    excluded += 1
                    continue
                if self._length(parent.response) > self.max_completion_tokens:
                    excluded += 1
                    continue
                dpo_rows.append({
                    "record_id": parent.record_id,
                    "prompt": parent.prompt,
                    "chosen": parent.response,
                    "rejected": record.response,
                    "source": parent.source,
                    "source_version": parent.source_version,
                    "evaluation_id": parent.evaluation_id,
                    "corruption_type": record.corruption_type,
                })
                continue
            if record.training_eligibility not in trusted:
                excluded += 1
                continue
            if self._length(record.response) > self.max_completion_tokens:
                excluded += 1
                continue
            sft_rows.append({
                "record_id": record.record_id,
                "messages": [
                    {"role": "user", "content": record.prompt},
                    {"role": "assistant", "content": record.response},
                ],
                "source": record.source,
                "source_version": record.source_version,
                "evaluation_id": record.evaluation_id,
                "training_eligibility": record.training_eligibility.value,
                "qualification_id": record.qualification_id,
                "qualification_source": record.qualification_source,
            })
        sft = self._write(output_dir / "sft.jsonl", sft_rows)
        dpo = self._write(output_dir / "dpo.jsonl", dpo_rows)
        body = {
            "name": name,
            "version": version,
            "source_manifest_hash": dataset_release.manifest_hash,
            "m2_evidence_id": m2_evidence_id,
            "m3_evidence_id": m3_evidence_id,
            "sft": sft.model_dump(),
            "dpo": dpo.model_dump(),
            "excluded_records": excluded,
        }
        release = TrainingDatasetRelease(**body, manifest_hash=sha256_json(body))
        (output_dir / "training-manifest.json").write_text(
            release.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        return release

    @staticmethod
    def _validate_admission(
        records: tuple[DatasetRecord, ...],
        dataset_manifest_path: Path,
        registry: MilestoneRegistry,
    ) -> tuple[str, str]:
        reports = {milestone: registry.report(milestone) for milestone in (Milestone.M2, Milestone.M3)}
        for milestone, report in reports.items():
            if report.status != GateStatus.APPROVED or report.evidence_id is None:
                raise ValueError(f"{milestone.value} must be approved before training export")

        manifest_path = dataset_manifest_path.resolve()
        m3_evidence = registry.current_evidence(Milestone.M3)
        if m3_evidence is None or m3_evidence.artifact_hashes.get(str(manifest_path)) != sha256_bytes(
            manifest_path.read_bytes()
        ):
            raise ValueError("approved M3 evidence does not contain the dataset manifest")

        m2_evidence = registry.current_evidence(Milestone.M2)
        if m2_evidence is None:
            raise ValueError("approved M2 evidence is unavailable")
        approved_qualification_hashes = set(m2_evidence.artifact_hashes.values())
        for record in records:
            if record.training_eligibility in {
                TrainingEligibility.GOLD,
                TrainingEligibility.SILVER,
            } and record.qualification_id not in approved_qualification_hashes:
                raise ValueError(
                    f"record {record.record_id} qualification is absent from approved M2 evidence"
                )
        return reports[Milestone.M2].evidence_id, reports[Milestone.M3].evidence_id

    @staticmethod
    def _length(text: str) -> int:
        # A conservative deterministic safety guard. Actual training must use
        # the base model tokenizer and revalidate sequence length before launch.
        return len(text.encode("utf-8"))

    @staticmethod
    def _write(path: Path, rows: list[dict[str, object]]) -> TrainingArtifact:
        payload = "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        )
        path.write_text(payload, encoding="utf-8")
        return TrainingArtifact(
            path=path.name, sha256=sha256_bytes(payload.encode("utf-8")), records=len(rows)
        )
