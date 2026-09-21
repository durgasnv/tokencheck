from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from tokencheck.datasets.models import ArtifactManifest, DatasetRecord, DatasetRelease
from tokencheck.hashing import sha256_bytes, sha256_json, sha256_text


class DatasetBuilder:
    def __init__(self, max_records_per_source: int = 10_000) -> None:
        if max_records_per_source <= 0:
            raise ValueError("source cap must be positive")
        self.max_records_per_source = max_records_per_source

    def load_jsonl(self, path: Path) -> tuple[DatasetRecord, ...]:
        if not path.is_file():
            raise FileNotFoundError(f"local dataset file not found: {path}")
        records: list[DatasetRecord] = []
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    records.append(DatasetRecord.model_validate_json(line))
                except Exception as error:
                    raise ValueError(f"invalid dataset record at line {line_number}: {error}") from error
        return tuple(records)

    def build(
        self, records: tuple[DatasetRecord, ...], output_dir: Path, name: str, version: str
    ) -> DatasetRelease:
        if not name.strip() or not version.strip():
            raise ValueError("dataset name and version are required")
        output_dir.mkdir(parents=True, exist_ok=True)
        unique: dict[str, DatasetRecord] = {}
        duplicates = capped = 0
        source_counts: Counter[str] = Counter()
        for record in records:
            content_hash = sha256_json({
                "prompt": record.prompt, "response": record.response,
                "reference": record.reference_answer,
            })
            if content_hash in unique:
                duplicates += 1
                continue
            if source_counts[record.source] >= self.max_records_per_source:
                capped += 1
                continue
            unique[content_hash] = record
            source_counts[record.source] += 1

        splits: dict[str, list[DatasetRecord]] = defaultdict(list)
        group_splits: dict[str, str] = {}
        for record in unique.values():
            split = group_splits.setdefault(record.source_group, self._split(record.source_group))
            splits[split].append(record)

        artifacts: dict[str, ArtifactManifest] = {}
        for split in ("train", "validation", "test"):
            split_records = sorted(splits[split], key=lambda item: item.record_id)
            target = output_dir / f"{split}.jsonl"
            payload = "".join(record.model_dump_json() + "\n" for record in split_records)
            target.write_text(payload, encoding="utf-8")
            artifacts[split] = ArtifactManifest(
                path=target.name, sha256=sha256_bytes(payload.encode()), records=len(split_records)
            )

        eligibility = Counter(record.training_eligibility.value for record in unique.values())
        body = {
            "name": name, "version": version, "input_records": len(records),
            "accepted_records": len(unique), "duplicate_records": duplicates,
            "capped_records": capped, "source_counts": dict(sorted(source_counts.items())),
            "eligibility_counts": dict(sorted(eligibility.items())),
            "splits": {key: value.model_dump(mode="json") for key, value in artifacts.items()},
        }
        release = DatasetRelease(**body, manifest_hash=sha256_json(body))
        (output_dir / "manifest.json").write_text(
            release.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        (output_dir / "DATA_CARD.md").write_text(self._data_card(release), encoding="utf-8")
        return release

    @staticmethod
    def _split(group: str) -> str:
        bucket = int(sha256_text(group)[:8], 16) % 100
        return "train" if bucket < 80 else "validation" if bucket < 90 else "test"

    @staticmethod
    def _data_card(release: DatasetRelease) -> str:
        sources = "\n".join(
            f"- {name}: {count}" for name, count in release.source_counts.items()
        ) or "- None"
        return (
            f"# {release.name} {release.version}\n\n"
            "This release was constructed from explicitly provisioned local records.\n\n"
            f"- Manifest hash: `{release.manifest_hash}`\n"
            f"- Accepted records: {release.accepted_records}\n"
            f"- Exact duplicates removed: {release.duplicate_records}\n"
            f"- Records removed by source caps: {release.capped_records}\n\n"
            f"## Sources\n\n{sources}\n\n"
            "## Limitations\n\n"
            "Automated and synthetic labels remain provenance-marked. Source groups cannot cross splits.\n"
        )
