import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tokencheck.cli import app
from tokencheck.hashing import sha256_file
from tokencheck.model_selection import (
    ModelCandidate,
    qualify_model_candidate,
    verify_qualified_assets,
)
from tokencheck.system.hardware import HardwareReport


runner = CliRunner()


def hardware(tmp_path: Path, memory: int = 32 * 1024**3) -> HardwareReport:
    return HardwareReport(
        operating_system="TestOS",
        kernel_release="1",
        architecture="x86_64",
        python_version="3.12",
        logical_cpus=8,
        memory_total_bytes=memory,
        memory_available_bytes=memory,
        disk_total_bytes=100 * 1024**3,
        disk_free_bytes=80 * 1024**3,
        accelerators=(),
        constraints=(),
        inspected_path=str(tmp_path),
    )


def candidate(model_path: Path, **updates) -> ModelCandidate:
    values = {
        "name": "fixture-model",
        "revision": "sha-fixture",
        "architecture": "FixtureForCausalLM",
        "parameter_count": 1000,
        "weight_dtype": "float32",
        "license": "Apache-2.0",
        "license_reviewed_by": "reviewer",
        "local_path": str(model_path),
        "context_window": 4096,
        "required_ram_bytes": 8 * 1024**3,
        "required_vram_bytes": 0,
        "required_disk_bytes": 1024,
        "requirements_source": "measured local dry load",
        "requirements_reviewed_by": "engineer",
        "languages": ("en",),
        "tasks": ("grounded_qa",),
    }
    values.update(updates)
    return ModelCandidate(**values)


def provision_model(path: Path) -> None:
    path.mkdir()
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"weights")


def test_model_candidate_qualification_hashes_assets(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    provision_model(model_path)

    report = qualify_model_candidate(candidate(model_path), hardware(tmp_path))

    assert report.compatible
    assert report.asset_hashes["model.safetensors"] == sha256_file(
        model_path / "model.safetensors"
    )
    assert report.failures == ()
    assert verify_qualified_assets(report) == ()

    (model_path / "model.safetensors").write_bytes(b"changed")
    assert "qualified model asset changed: model.safetensors" in verify_qualified_assets(
        report
    )


def test_model_candidate_rejects_capacity_and_remote_code(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    provision_model(model_path)
    report = qualify_model_candidate(
        candidate(
            model_path,
            required_ram_bytes=64 * 1024**3,
            trust_remote_code_required=True,
        ),
        hardware(tmp_path),
    )

    assert not report.compatible
    assert "declared RAM requirement exceeds detected capacity" in report.failures
    assert "models requiring remote code are prohibited" in report.failures


def test_model_candidate_requires_requirement_provenance(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    provision_model(model_path)

    values = candidate(model_path).model_dump()
    values["requirements_source"] = ""
    with pytest.raises(ValueError, match="requirements source"):
        ModelCandidate.model_validate(values)


def test_model_qualification_cli_writes_report(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    provision_model(model_path)
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(candidate(model_path).model_dump_json(), encoding="utf-8")
    hardware_path = tmp_path / "hardware.json"
    hardware_path.write_text(hardware(tmp_path).model_dump_json(), encoding="utf-8")
    output_path = tmp_path / "qualification.json"

    result = runner.invoke(
        app,
        [
            "models", "qualify", "--candidate", str(candidate_path),
            "--hardware", str(hardware_path), "--output", str(output_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(output_path.read_text(encoding="utf-8"))["compatible"] is True
