from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import BaseModel, ConfigDict, Field

from tokencheck.hashing import sha256_bytes, sha256_json


class RunManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    run_type: str
    code_revision: str
    model_revision: str
    dataset_manifest_hash: str | None = None
    configuration: dict[str, object] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    artifact_hashes: dict[str, str] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class LocalRunRegistry:
    """Append-only, local experiment manifests keyed by content hash."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def register(self, manifest: RunManifest) -> str:
        payload = manifest.model_dump_json(indent=2).encode("utf-8") + b"\n"
        digest = sha256_json(manifest.model_dump(mode="json"))
        target = self.root / f"{digest}.json"
        if target.exists():
            if target.read_bytes() != payload:
                raise RuntimeError("run manifest hash collision")
            return digest
        self._atomic_write(target, payload)
        return digest

    def load(self, digest: str) -> RunManifest:
        path = self.root / f"{digest}.json"
        payload = path.read_bytes()
        manifest = RunManifest.model_validate_json(payload)
        if sha256_json(manifest.model_dump(mode="json")) != digest:
            raise RuntimeError("run manifest checksum mismatch")
        return manifest

    @staticmethod
    def artifact_hash(path: Path) -> str:
        return sha256_bytes(path.read_bytes())

    @staticmethod
    def _atomic_write(target: Path, payload: bytes) -> None:
        with NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_path = Path(temporary.name)
        try:
            os.replace(temporary_path, target)
        finally:
            temporary_path.unlink(missing_ok=True)
