from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tokencheck.artifacts import ArtifactStore
from tokencheck.generation.registry import default_registry
from tokencheck.orchestrator import InteractionOrchestrator
from tokencheck.storage.repository import InteractionRepository


@dataclass(frozen=True)
class RuntimePaths:
    root: Path

    @property
    def database(self) -> Path:
        return self.root / "tokencheck.sqlite3"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"


def build_orchestrator(root: Path, model_name: str = "echo") -> InteractionOrchestrator:
    paths = RuntimePaths(root.resolve())
    repository = InteractionRepository(paths.database)
    repository.initialize()
    artifacts = ArtifactStore(paths.artifacts)
    generator = default_registry().create(model_name)
    return InteractionOrchestrator(repository, artifacts, generator)


def build_huggingface_orchestrator(
    root: Path,
    model_path: Path,
    revision: str,
    context_window: int,
    device: str,
) -> InteractionOrchestrator:
    # Imported lazily so the default offline reference runtime has no torch or
    # transformers dependency.
    from tokencheck.generation.huggingface import HuggingFaceLocalGenerator

    paths = RuntimePaths(root.resolve())
    repository = InteractionRepository(paths.database)
    repository.initialize()
    artifacts = ArtifactStore(paths.artifacts)
    generator = HuggingFaceLocalGenerator(
        model_path=model_path,
        revision=revision,
        context_window=context_window,
        device=device,
    )
    return InteractionOrchestrator(repository, artifacts, generator)
