from pathlib import Path

import pytest

from tokencheck.artifacts import ArtifactStore


def test_artifacts_are_content_addressed_and_verified(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    digest = store.put_text("hello")
    assert store.put_text("hello") == digest
    assert store.get_text(digest) == "hello"
    assert store.path_for(digest).is_file()


def test_invalid_artifact_digest_is_rejected(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        store.path_for("../unsafe")
