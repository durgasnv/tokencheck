from __future__ import annotations

import os
import platform
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class HardwareModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class AcceleratorInfo(HardwareModel):
    vendor: str
    name: str
    memory_bytes: int = Field(ge=0)
    driver_version: str


class HardwareReport(HardwareModel):
    schema_version: str = "1.0.0"
    operating_system: str
    kernel_release: str
    architecture: str
    python_version: str
    logical_cpus: int = Field(gt=0)
    memory_total_bytes: int = Field(gt=0)
    memory_available_bytes: int = Field(ge=0)
    disk_total_bytes: int = Field(gt=0)
    disk_free_bytes: int = Field(ge=0)
    accelerators: tuple[AcceleratorInfo, ...]
    constraints: tuple[str, ...]
    inspected_path: str
    network_required: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def _memory_bytes() -> tuple[int, int]:
    values: dict[str, int] = {}
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            name, _, raw = line.partition(":")
            if name in {"MemTotal", "MemAvailable"}:
                values[name] = int(raw.strip().split()[0]) * 1024
    if "MemTotal" in values:
        return values["MemTotal"], values.get("MemAvailable", 0)
    page_size = int(os.sysconf("SC_PAGE_SIZE"))
    total = page_size * int(os.sysconf("SC_PHYS_PAGES"))
    available = page_size * int(os.sysconf("SC_AVPHYS_PAGES"))
    return total, available


def _nvidia_command() -> Path | None:
    located = shutil.which("nvidia-smi")
    candidates = (
        Path(located) if located else None,
        Path("/usr/lib/wsl/lib/nvidia-smi"),
        Path("/usr/bin/nvidia-smi"),
        Path("/usr/local/bin/nvidia-smi"),
    )
    return next((path for path in candidates if path is not None and path.is_file()), None)


def _parse_nvidia_csv(payload: str) -> tuple[AcceleratorInfo, ...]:
    accelerators: list[AcceleratorInfo] = []
    for line in payload.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            continue
        name, memory_mib, driver = parts
        try:
            memory_bytes = int(memory_mib) * 1024 * 1024
        except ValueError:
            continue
        accelerators.append(AcceleratorInfo(
            vendor="NVIDIA",
            name=name,
            memory_bytes=memory_bytes,
            driver_version=driver,
        ))
    return tuple(accelerators)


def _accelerators() -> tuple[AcceleratorInfo, ...]:
    command = _nvidia_command()
    if command is None:
        return ()
    result = subprocess.run(
        [
            str(command),
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
    )
    return _parse_nvidia_csv(result.stdout) if result.returncode == 0 else ()


def inspect_hardware(inspected_path: Path) -> HardwareReport:
    resolved = inspected_path.resolve()
    disk = shutil.disk_usage(resolved)
    memory_total, memory_available = _memory_bytes()
    accelerators = _accelerators()
    constraints: list[str] = []
    if not accelerators:
        constraints.append("no supported GPU was detected; GPU training is not confirmed")
    if memory_total < 16 * 1024**3:
        constraints.append("system memory is below 16 GiB; use small models and conservative settings")
    if disk.free < 50 * 1024**3:
        constraints.append("free disk is below 50 GiB; model and checkpoint capacity is limited")
    return HardwareReport(
        operating_system=platform.system(),
        kernel_release=platform.release(),
        architecture=platform.machine(),
        python_version=platform.python_version(),
        logical_cpus=os.cpu_count() or 1,
        memory_total_bytes=memory_total,
        memory_available_bytes=memory_available,
        disk_total_bytes=disk.total,
        disk_free_bytes=disk.free,
        accelerators=accelerators,
        constraints=tuple(constraints),
        inspected_path=str(resolved),
    )
