from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

from tokencheck.hashing import sha256_bytes, sha256_json
from tokencheck.training.models import (
    TrainingDatasetRelease,
    TrainingExecutionResult,
    TrainingMethod,
    TrainingRunConfig,
)


_OFFLINE_ENVIRONMENT = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "DISABLE_TELEMETRY": "1",
    "WANDB_DISABLED": "true",
}


class TrainingBackend(Protocol):
    def train(
        self, config: TrainingRunConfig, artifact_path: Path, output_dir: Path
    ) -> dict[str, float]: ...


class LocalTRLBackend:
    """TRL training backend restricted to local model and dataset assets."""

    def train(
        self, config: TrainingRunConfig, artifact_path: Path, output_dir: Path
    ) -> dict[str, float]:
        from datasets import Dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

        model_path = str(Path(config.local_model_path).resolve())
        model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False
        )
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False
        )
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError("local tokenizer requires an EOS or padding token")
            tokenizer.pad_token = tokenizer.eos_token
        dataset = Dataset.from_json(str(artifact_path))
        peft_config = (
            LoraConfig(
                task_type="CAUSAL_LM",
                target_modules="all-linear",
                r=config.lora_rank,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                bias="none",
            )
            if config.use_lora else None
        )
        common = {
            "output_dir": str(output_dir),
            "num_train_epochs": config.epochs,
            "learning_rate": config.learning_rate,
            "per_device_train_batch_size": config.per_device_batch_size,
            "gradient_accumulation_steps": config.gradient_accumulation_steps,
            "max_length": config.max_sequence_tokens,
            "seed": config.seed,
            "report_to": "none",
            "push_to_hub": False,
            "save_strategy": "epoch",
        }
        if config.method == TrainingMethod.SFT:
            arguments = SFTConfig(**common, completion_only_loss=True)
            trainer = SFTTrainer(
                model=model,
                args=arguments,
                train_dataset=dataset,
                processing_class=tokenizer,
                peft_config=peft_config,
            )
        else:
            arguments = DPOConfig(**common)
            trainer = DPOTrainer(
                model=model,
                args=arguments,
                train_dataset=dataset,
                processing_class=tokenizer,
                peft_config=peft_config,
            )
        outcome = trainer.train()
        trainer.save_model(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))
        return {
            str(name): float(value)
            for name, value in outcome.metrics.items()
            if isinstance(value, (int, float))
        }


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
    required = (
        {"prompt", "completion"}
        if config.method.value == "sft"
        else {"prompt", "chosen", "rejected"}
    )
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


def execute_training(
    config: TrainingRunConfig,
    active_model_dir: Path | None = None,
    backend: TrainingBackend | None = None,
) -> TrainingExecutionResult:
    """Run an explicitly enabled local training job and atomically publish its output."""
    if config.dry_run:
        raise ValueError("training execution requires dry_run to be false")
    report = validate_dry_run(config, active_model_dir)
    if backend is None and not report["launchable"]:
        missing = sorted(name for name, present in report["dependencies"].items() if not present)
        raise RuntimeError(f"local training dependencies are missing: {', '.join(missing)}")
    selected_backend = backend or LocalTRLBackend()
    output_dir = Path(config.output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"training output already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    previous = {name: os.environ.get(name) for name in _OFFLINE_ENVIRONMENT}
    with TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temporary:
        staging = Path(temporary)
        try:
            os.environ.update(_OFFLINE_ENVIRONMENT)
            metrics = selected_backend.train(
                config, Path(str(report["training_artifact"])), staging
            )
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        artifact_hashes = {
            str(path.relative_to(staging)): sha256_bytes(path.read_bytes())
            for path in sorted(staging.rglob("*"))
            if path.is_file()
        }
        result = TrainingExecutionResult(
            config_hash=str(report["config_hash"]),
            training_manifest_hash=config.training_manifest_hash,
            method=config.method,
            model_revision=config.base_model.revision,
            output_dir=str(output_dir),
            metrics=metrics,
            artifact_hashes=artifact_hashes,
        )
        (staging / "training-result.json").write_text(
            result.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        os.replace(staging, output_dir)
        return result
