from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from tokencheck.hashing import sha256_bytes, sha256_json
from tokencheck.training.models import TrainingDatasetRelease, TrainingRunConfig


def _inside(path: Path, directory: Path) -> bool:
    return path == directory or path.is_relative_to(directory)


def _verify_training_data(config: TrainingRunConfig) -> tuple[TrainingDatasetRelease, Path]:
    manifest_path = Path(config.training_manifest_path).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"training manifest not found: {manifest_path}")
    release = TrainingDatasetRelease.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )
    body = {
        "name": release.name,
        "version": release.version,
        "source_manifest_hash": release.source_manifest_hash,
        "m2_evidence_id": release.m2_evidence_id,
        "m3_evidence_id": release.m3_evidence_id,
        "sft": release.sft.model_dump(mode="json"),
        "dpo": release.dpo.model_dump(mode="json"),
        "excluded_records": release.excluded_records,
    }
    if sha256_json(body) != release.manifest_hash:
        raise ValueError("training manifest hash does not match its contents")
    if config.training_manifest_hash != release.manifest_hash:
        raise ValueError("training configuration references a different manifest hash")

    artifact = release.sft if config.method.value == "sft" else release.dpo
    artifact_path = (manifest_path.parent / artifact.path).resolve()
    if artifact_path.parent != manifest_path.parent.resolve():
        raise ValueError("training artifact escapes manifest directory")
    if not artifact_path.is_file():
        raise FileNotFoundError(f"training artifact not found: {artifact_path}")
    payload = artifact_path.read_bytes()
    if sha256_bytes(payload) != artifact.sha256:
        raise ValueError("training artifact checksum mismatch")
    rows = [line for line in payload.decode("utf-8").splitlines() if line.strip()]
    if len(rows) != artifact.records:
        raise ValueError("training artifact record count mismatch")
    if not rows:
        raise ValueError(f"training artifact contains no {config.method.value} records")
    required = {"messages"} if config.method.value == "sft" else {"prompt", "chosen", "rejected"}
    for line_number, line in enumerate(rows, start=1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid training JSON at line {line_number}") from error
        if not isinstance(row, dict) or not required.issubset(row):
            raise ValueError(f"invalid {config.method.value} row at line {line_number}")
    return release, artifact_path


def validate_dry_run(config: TrainingRunConfig, active_model_dir: Path | None = None) -> dict[str, object]:
    """Validate an offline launch without loading weights or modifying models."""
    model_path = Path(config.local_model_path).resolve()
    output_dir = Path(config.output_dir).resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(f"local model directory not found: {model_path}")
    if _inside(output_dir, model_path):
        raise ValueError("training output must not be inside the base model directory")
    if active_model_dir is not None and _inside(output_dir, active_model_dir.resolve()):
        raise ValueError("training output must not be inside the active model directory")
    release, artifact_path = _verify_training_data(config)
    dependencies = {
        name: importlib.util.find_spec(name) is not None
        for name in ("torch", "transformers", "datasets", "accelerate", "peft", "trl")
    }
    return {
        "config_hash": sha256_json(config.model_dump(mode="json")),
        "method": config.method.value,
        "model_path": str(model_path),
        "output_dir": str(output_dir),
        "training_manifest": str(Path(config.training_manifest_path).resolve()),
        "training_manifest_hash": release.manifest_hash,
        "training_artifact": str(artifact_path),
        "training_records": release.sft.records if config.method.value == "sft" else release.dpo.records,
        "dependencies": dependencies,
        "launchable": all(dependencies.values()),
        "network_required": False,
        "dry_run": config.dry_run,
    }
