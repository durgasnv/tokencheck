from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from tokencheck.hashing import sha256_bytes


class ArtifactStore:
    """Immutable content-addressed storage rooted at a local directory."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def put_bytes(self, data: bytes) -> str:
        digest = sha256_bytes(data)
        target = self.path_for(digest)
        if target.exists():
            if target.read_bytes() != data:
                raise RuntimeError(f"artifact hash collision at {target}")
            return digest
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
            temporary.write(data)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_path = Path(temporary.name)
        try:
            os.replace(temporary_path, target)
        finally:
            temporary_path.unlink(missing_ok=True)
        return digest

    def put_text(self, text: str) -> str:
        return self.put_bytes(text.encode("utf-8"))

    def get_bytes(self, digest: str) -> bytes:
        data = self.path_for(digest).read_bytes()
        if sha256_bytes(data) != digest:
            raise RuntimeError(f"artifact checksum mismatch: {digest}")
        return data

    def get_text(self, digest: str) -> str:
        return self.get_bytes(digest).decode("utf-8")

    def path_for(self, digest: str) -> Path:
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError("artifact digest must be a lowercase SHA-256 hex string")
        return self.root / digest[:2] / digest[2:]
