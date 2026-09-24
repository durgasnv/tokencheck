from __future__ import annotations

import importlib.util
from pathlib import Path

from tokencheck.hashing import sha256_json
from tokencheck.training.models import TrainingRunConfig


def validate_dry_run(config: TrainingRunConfig, active_model_dir: Path | None = None) -> dict[str, object]:
    """Validate an offline launch without loading weights or modifying models."""
    model_path = Path(config.local_model_path).resolve()
    output_dir = Path(config.output_dir).resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(f"local model directory not found: {model_path}")
    if active_model_dir is not None and output_dir == active_model_dir.resolve():
        raise ValueError("training output must not be the active model directory")
    dependencies = {
        name: importlib.util.find_spec(name) is not None
        for name in ("torch", "transformers", "datasets", "accelerate", "peft", "trl")
    }
    return {
        "config_hash": sha256_json(config.model_dump(mode="json")),
        "method": config.method.value,
        "model_path": str(model_path),
        "output_dir": str(output_dir),
        "dependencies": dependencies,
        "launchable": all(dependencies.values()),
        "network_required": False,
        "dry_run": config.dry_run,
    }
