import json
from pathlib import Path

from typer.testing import CliRunner

from tokencheck.cli import app
from tokencheck.domain import (
    FailedInteractionRecord,
    FailureStage,
    GenerationParameters,
    Message,
    ModelIdentity,
)
from tokencheck.runtime import RuntimePaths
from tokencheck.storage.repository import InteractionRepository


runner = CliRunner()


def test_doctor_reports_offline_runtime(tmp_path: Path) -> None:
    result = runner.invoke(app, ["doctor", "--root", str(tmp_path / "var")])
    assert result.exit_code == 0
    report = json.loads(result.stdout)
    assert report["network_required"] is False
    assert "echo" in report["registered_models"]


def test_interact_and_baseline_commands(tmp_path: Path) -> None:
    root = tmp_path / "var"
    interaction = runner.invoke(
        app,
        [
            "interact",
            "--root",
            str(root),
            "--prompt",
            "hello",
            "--request-id",
            "cli-test",
        ],
    )
    assert interaction.exit_code == 0, interaction.output
    record = json.loads(interaction.stdout)
    assert record["generation"]["response"] == "Echo: hello"

    baseline = runner.invoke(app, ["baseline", "--root", str(root)])
    assert baseline.exit_code == 0, baseline.output
    assert "Interactions: 1" in baseline.stdout


def test_batch_generation_is_idempotent(tmp_path: Path) -> None:
    source = tmp_path / "input.jsonl"
    output = tmp_path / "output.jsonl"
    source.write_text('{"request_id":"batch-1","prompt":"hello"}\n', encoding="utf-8")
    args = [
        "generate",
        "--root",
        str(tmp_path / "var"),
        "--input",
        str(source),
        "--output",
        str(output),
    ]
    first = runner.invoke(app, args)
    second = runner.invoke(app, args)
    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output
    assert json.loads(output.read_text(encoding="utf-8"))["client_request_id"] == "batch-1"


def test_evaluate_command_uses_local_evidence(tmp_path: Path) -> None:
    root = tmp_path / "var"
    generated = runner.invoke(
        app,
        ["interact", "--root", str(root), "--prompt", "Paris is in France.", "--request-id", "eval"],
    )
    interaction = json.loads(generated.stdout)
    evidence = tmp_path / "evidence.jsonl"
    evidence.write_text(
        json.dumps({
            "evidence_id": "geo", "text": "Echo: Paris is in France.",
            "source": "fixture", "source_version": "1", "authoritative": True,
        }) + "\n",
        encoding="utf-8",
    )
    result = runner.invoke(
        app,
        ["evaluate", "--root", str(root), interaction["interaction_id"], "--evidence", str(evidence)],
    )
    assert result.exit_code == 0, result.output
    evaluation = json.loads(result.stdout)
    assert evaluation["claims"][0]["label"] == "supported"
    evidence_hash = evaluation["evidence_artifact_sha256"]
    evidence_artifact = root / "artifacts" / evidence_hash[:2] / evidence_hash[2:]
    assert evidence_artifact.is_file()


def test_cycle_cli_rejects_skipping_required_stages(tmp_path: Path) -> None:
    cycles = tmp_path / "cycles"
    created = runner.invoke(
        app,
        ["cycle", "create", "cycle-1", "--cycles-root", str(cycles),
         "--actor", "operator", "--reason", "start"],
    )
    assert created.exit_code == 0, created.output
    evidence = tmp_path / "evidence.json"
    evidence.write_text("{}", encoding="utf-8")
    skipped = runner.invoke(
        app,
        ["cycle", "advance", "cycle-1", "--cycles-root", str(cycles),
         "--stage", "trained", "--actor", "operator", "--reason", "skip",
         "--evidence", str(evidence)],
    )
    assert skipped.exit_code != 0


def test_monitor_cli_contains_only_aggregate_fields(tmp_path: Path) -> None:
    root = tmp_path / "var"
    repository = InteractionRepository(RuntimePaths(root).database)
    repository.initialize()
    repository.save_failure(
        FailedInteractionRecord(
            client_request_id="monitor-failure",
            stage=FailureStage.GENERATION,
            messages=(Message(role="user", content="private prompt"),),
            model=ModelIdentity(
                name="fixture",
                revision="1",
                runtime="test",
                runtime_version="1",
            ),
            parameters=GenerationParameters(),
            error_type="RuntimeError",
            error_message="inference failed",
            code_version="test",
        )
    )

    result = runner.invoke(app, ["monitor", "--root", str(root)])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["interactions"] == 0
    assert report["failures"] == 1
    assert "prompt" not in report


def test_milestone_cli_requires_approval_after_evidence(tmp_path: Path) -> None:
    registry = tmp_path / "milestones"
    artifact = tmp_path / "spec.md"
    artifact.write_text("spec", encoding="utf-8")
    evidence = runner.invoke(
        app,
        ["milestone", "evidence", "M0", "--registry-root", str(registry),
         "--artifact", str(artifact), "--summary", "ready", "--submitted-by", "engineer"],
    )
    assert evidence.exit_code == 0, evidence.output
    status = runner.invoke(
        app, ["milestone", "status", "M0", "--registry-root", str(registry)]
    )
    assert json.loads(status.stdout)[0]["status"] == "ready_for_approval"


def test_token_fixture_cli_round_trip(tmp_path: Path) -> None:
    fixtures = tmp_path / "fixtures.jsonl"
    captured = runner.invoke(
        app,
        ["tokens", "capture-fixture", "--prompt", "café", "--fixture-id", "one",
         "--reviewed-by", "reviewer", "--output", str(fixtures)],
    )
    assert captured.exit_code == 0, captured.output
    verified = runner.invoke(
        app, ["tokens", "verify-fixtures", "--fixtures", str(fixtures)]
    )
    assert verified.exit_code == 0, verified.output
    assert json.loads(verified.stdout)["passed"] is True


def test_model_benchmark_cli_writes_operational_report(tmp_path: Path) -> None:
    suite = tmp_path / "suite.jsonl"
    suite.write_text(
        json.dumps({
            "case_id": "plain",
            "messages": [{"role": "user", "content": "hello"}],
            "task": "instruction_following",
            "language": "en",
            "domain": "general",
        }) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "benchmark.json"
    result = runner.invoke(
        app,
        [
            "models", "benchmark", "--suite", str(suite), "--output", str(output),
            "--benchmark-id", "cli-fixture", "--root", str(tmp_path / "var"),
        ],
    )

    assert result.exit_code == 0, result.output
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["generated"] == 1
    assert report["network_required"] is False


def test_real_model_benchmark_requires_qualification(tmp_path: Path) -> None:
    suite = tmp_path / "suite.jsonl"
    suite.write_text("", encoding="utf-8")
    model = tmp_path / "model"
    model.mkdir()
    result = runner.invoke(
        app,
        [
            "models", "benchmark", "--suite", str(suite),
            "--output", str(tmp_path / "out.json"), "--benchmark-id", "real",
            "--model", "huggingface-local", "--model-path", str(model),
        ],
    )

    assert result.exit_code != 0
    assert "--qualification is required" in result.output
