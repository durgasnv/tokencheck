from pathlib import Path

import pytest

from tokencheck.deployment.models import DeploymentMode
from tokencheck.deployment.registry import LocalDeploymentRegistry
from tokencheck.deployment.replay import replay
from tokencheck.domain import Message, ModelIdentity
from tokencheck.generation.echo import EchoGenerator
from tokencheck.monitoring.report import MonitoringReport, compare_reports
from tokencheck.tracking.registry import LocalRunRegistry, RunManifest


def identity(name: str) -> ModelIdentity:
    return ModelIdentity(name=name, revision="1", runtime="local", runtime_version="1")


def register(registry: LocalDeploymentRegistry, tmp_path: Path, candidate: str):
    artifact = tmp_path / f"{candidate}.bin"
    artifact.write_bytes(candidate.encode())
    return registry.register(
        candidate, identity(candidate), (artifact,), "a" * 64, "b" * 64, "c" * 64, "d" * 64
    )


def test_activation_verifies_artifacts_and_rolls_back(tmp_path: Path) -> None:
    registry = LocalDeploymentRegistry(tmp_path / "registry")
    register(registry, tmp_path, "one")
    register(registry, tmp_path, "two")
    registry.activate("one", "reviewer", "initial approval")
    registry.activate("two", "reviewer", "candidate passed")
    rollback = registry.rollback("reviewer", "protected metric alert")
    assert rollback.mode == DeploymentMode.ROLLBACK
    assert registry.current_candidate_id() == "one"


def test_activation_rejects_mutated_artifact(tmp_path: Path) -> None:
    registry = LocalDeploymentRegistry(tmp_path / "registry")
    manifest = register(registry, tmp_path, "candidate")
    Path(manifest.artifacts[0].path).write_text("changed", encoding="utf-8")
    with pytest.raises(RuntimeError, match="verification"):
        registry.activate("candidate", "reviewer", "should fail")


def test_registry_rejects_unsafe_candidate_id(tmp_path: Path) -> None:
    registry = LocalDeploymentRegistry(tmp_path / "registry")
    artifact = tmp_path / "model.bin"
    artifact.write_bytes(b"model")
    with pytest.raises(ValueError, match="path-safe"):
        registry.register(
            "../outside", identity("candidate"), (artifact,),
            "a" * 64, "b" * 64, "c" * 64, "d" * 64,
        )


def test_run_registry_is_content_addressed(tmp_path: Path) -> None:
    registry = LocalRunRegistry(tmp_path / "runs")
    manifest = RunManifest(
        run_id="run", run_type="evaluation", code_revision="abc", model_revision="model"
    )
    digest = registry.register(manifest)
    assert registry.load(digest) == manifest


def test_replay_is_bounded() -> None:
    workloads = ((Message(role="user", content="hello"),),)
    assert replay(EchoGenerator(), workloads).prompts == 1
    with pytest.raises(ValueError, match="limit"):
        replay(EchoGenerator(), workloads, limit=0)


def test_monitoring_alerts_without_storing_prompt_text() -> None:
    baseline = MonitoringReport(
        interactions=10, evaluations=10, failures=0, truncations=0,
        mean_latency_ms=10, mean_input_tokens=10, mean_output_tokens=10,
        mean_hallucination_probability=0.1, mean_evaluator_disagreement=0.1,
        abstention_rate=0.1,
    )
    current = baseline.model_copy(update={"mean_hallucination_probability": 0.2})
    alerts = compare_reports(baseline, current, threshold=0.2)
    assert [alert.metric for alert in alerts] == ["mean_hallucination_probability"]
    assert "prompt" not in baseline.model_dump_json()
