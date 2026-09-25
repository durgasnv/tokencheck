from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tokencheck.hashing import sha256_file, sha256_json
from tokencheck.system.hardware import HardwareReport


class SelectionModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ModelCandidate(SelectionModel):
    name: str
    revision: str
    architecture: str
    parameter_count: int = Field(gt=0)
    weight_dtype: str
    license: str
    license_reviewed_by: str
    local_path: str
    context_window: int = Field(gt=0)
    required_ram_bytes: int = Field(ge=0)
    required_vram_bytes: int = Field(ge=0)
    required_disk_bytes: int = Field(ge=0)
    requirements_source: str
    requirements_reviewed_by: str
    languages: tuple[str, ...]
    tasks: tuple[str, ...]
    trust_remote_code_required: bool = False

    @model_validator(mode="after")
    def required_text_is_present(self) -> "ModelCandidate":
        required = {
            "name": self.name,
            "revision": self.revision,
            "architecture": self.architecture,
            "weight dtype": self.weight_dtype,
            "license": self.license,
            "license reviewer": self.license_reviewed_by,
            "requirements source": self.requirements_source,
            "requirements reviewer": self.requirements_reviewed_by,
        }
        missing = [name for name, value in required.items() if not value.strip()]
        if missing:
            raise ValueError(f"missing model candidate values: {', '.join(missing)}")
        if not self.languages or not self.tasks:
            raise ValueError("model candidate requires at least one language and task")
        return self


class ModelQualificationReport(SelectionModel):
    candidate: ModelCandidate
    candidate_hash: str
    hardware_report_hash: str
    asset_hashes: dict[str, str]
    asset_bytes: int = Field(ge=0)
    compatible: bool
    failures: tuple[str, ...]
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def verify_qualified_assets(report: ModelQualificationReport) -> tuple[str, ...]:
    failures: list[str] = []
    if not report.compatible:
        failures.append("model qualification report is not compatible")
    model_path = Path(report.candidate.local_path).resolve()
    if not model_path.is_dir():
        return (*failures, "qualified model directory does not exist")
    files = tuple(sorted(path for path in model_path.rglob("*") if path.is_file()))
    if any(path.is_symlink() for path in files):
        failures.append("qualified model directory contains symbolic links")
    current_paths = {
        str(path.relative_to(model_path)): path for path in files if not path.is_symlink()
    }
    if set(current_paths) != set(report.asset_hashes):
        failures.append("qualified model file set changed")
    for relative_path in sorted(set(current_paths) & set(report.asset_hashes)):
        if sha256_file(current_paths[relative_path]) != report.asset_hashes[relative_path]:
            failures.append(f"qualified model asset changed: {relative_path}")
    if sum(path.stat().st_size for path in current_paths.values()) != report.asset_bytes:
        failures.append("qualified model asset size changed")
    return tuple(failures)


def qualify_model_candidate(
    candidate: ModelCandidate, hardware: HardwareReport
) -> ModelQualificationReport:
    model_path = Path(candidate.local_path).resolve()
    failures: list[str] = []
    if not model_path.is_dir():
        failures.append("local model directory does not exist")
        files: tuple[Path, ...] = ()
    else:
        files = tuple(
            sorted(path for path in model_path.rglob("*") if path.is_file())
        )
        if any(path.is_symlink() for path in files):
            failures.append("model directory contains symbolic links")
        names = {path.name for path in files}
        if "config.json" not in names:
            failures.append("model config.json is missing")
        if "tokenizer_config.json" not in names:
            failures.append("tokenizer_config.json is missing")
        if not any(path.suffix == ".safetensors" or path.name == "pytorch_model.bin" for path in files):
            failures.append("supported local model weights are missing")
    if candidate.trust_remote_code_required:
        failures.append("models requiring remote code are prohibited")
    if candidate.required_ram_bytes > hardware.memory_total_bytes:
        failures.append("declared RAM requirement exceeds detected capacity")
    maximum_vram = max((item.memory_bytes for item in hardware.accelerators), default=0)
    if candidate.required_vram_bytes > maximum_vram:
        failures.append("declared VRAM requirement exceeds detected capacity")
    if candidate.required_disk_bytes > hardware.disk_free_bytes:
        failures.append("declared disk requirement exceeds detected free space")

    asset_hashes = {
        str(path.relative_to(model_path)): sha256_file(path)
        for path in files
        if not path.is_symlink()
    }
    normalized_candidate = candidate.model_copy(update={"local_path": str(model_path)})
    return ModelQualificationReport(
        candidate=normalized_candidate,
        candidate_hash=sha256_json(normalized_candidate.model_dump(mode="json")),
        hardware_report_hash=sha256_json(
            hardware.model_dump(mode="json", exclude={"created_at"})
        ),
        asset_hashes=asset_hashes,
        asset_bytes=sum(path.stat().st_size for path in files if not path.is_symlink()),
        compatible=not failures,
        failures=tuple(failures),
    )
