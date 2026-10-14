from __future__ import annotations

import json
import platform
import sys
from importlib.util import find_spec
from pathlib import Path
from typing import Annotated, Any

import typer

from tokencheck import __version__
from tokencheck.annotation.calibration import evaluate_calibration_gate
from tokencheck.annotation.models import (
    AdjudicatedClaim,
    CalibrationGateConfig,
    EvaluatorPrediction,
    HumanClaimAnnotation,
)
from tokencheck.annotation.reliability import agreement_report
from tokencheck.annotation.store import AnnotationStore
from tokencheck.artifacts import ArtifactStore
from tokencheck.baseline import markdown_report, summarize
from tokencheck.benchmark import BenchmarkCase, run_benchmark
from tokencheck.continuous.cycle import LearningCycleRegistry
from tokencheck.continuous.models import CycleStage, SelectionCandidate
from tokencheck.continuous.selection import AuditSelectionPolicy
from tokencheck.deployment.models import DeploymentMode
from tokencheck.deployment.registry import LocalDeploymentRegistry
from tokencheck.domain import GenerationParameters, Message
from tokencheck.datasets.builder import DatasetBuilder
from tokencheck.datasets.models import DatasetRelease
from tokencheck.datasets.synthetic import generate_corruptions
from tokencheck.domain import EvidenceDocument
from tokencheck.evaluation.pipeline import EvaluationPipeline
from tokencheck.generation.registry import default_registry as generator_registry
from tokencheck.hashing import sha256_text
from tokencheck.governance.models import Milestone
from tokencheck.governance.registry import MilestoneRegistry
from tokencheck.monitoring.report import build_report
from tokencheck.model_selection import (
    ModelCandidate,
    ModelQualificationReport,
    qualify_model_candidate,
    verify_qualified_assets,
)
from tokencheck.runtime import (
    RuntimePaths,
    build_huggingface_orchestrator,
    build_orchestrator,
)
from tokencheck.storage.repository import InteractionRepository
from tokencheck.system.hardware import inspect_hardware
from tokencheck.system.hardware import HardwareReport
from tokencheck.tokenization.registry import default_registry as tokenizer_registry
from tokencheck.training.builder import TrainingDatasetBuilder
from tokencheck.training.models import TrainingRunConfig
from tokencheck.training.runner import execute_training, validate_dry_run
from tokencheck.verification.tokens import (
    TokenGoldenFixture,
    capture_fixture,
    verify_token_fixtures,
)

app = typer.Typer(
    name="tokencheck",
    help="Local-only response generation and token analysis.",
    no_args_is_help=True,
)
tokens_app = typer.Typer(help="Inspect model-specific tokenization.")
models_app = typer.Typer(help="Inspect locally registered model adapters.")
dataset_app = typer.Typer(help="Build qualified local datasets.")
training_app = typer.Typer(help="Export and validate local post-training inputs.")
deployment_app = typer.Typer(help="Manage verified local model activation and rollback.")
cycle_app = typer.Typer(help="Manage guarded continuous-learning cycles.")
audit_app = typer.Typer(help="Select delayed records for human audit.")
milestone_app = typer.Typer(help="Manage immutable milestone evidence and approvals.")
annotation_app = typer.Typer(help="Manage local human annotations and calibration.")
hardware_app = typer.Typer(help="Inspect local hardware without network access.")
app.add_typer(tokens_app, name="tokens")
app.add_typer(models_app, name="models")
app.add_typer(dataset_app, name="dataset")
app.add_typer(training_app, name="training")
app.add_typer(deployment_app, name="deployment")
app.add_typer(cycle_app, name="cycle")
app.add_typer(audit_app, name="audit")
app.add_typer(milestone_app, name="milestone")
app.add_typer(annotation_app, name="annotation")
app.add_typer(hardware_app, name="hardware")

RootOption = Annotated[
    Path,
    typer.Option("--root", help="Local runtime directory for the database and artifacts."),
]


def _messages(prompt: str, system: str | None) -> tuple[Message, ...]:
    result: list[Message] = []
    if system:
        result.append(Message(role="system", content=system))
    result.append(Message(role="user", content=prompt))
    return tuple(result)


def _orchestrator(
    root: Path,
    model: str,
    model_path: Path | None,
    revision: str,
    context_window: int,
    device: str,
):
    if model_path is None:
        return build_orchestrator(root, model)
    if model != "huggingface-local":
        raise typer.BadParameter("--model-path requires --model huggingface-local")
    return build_huggingface_orchestrator(
        root, model_path, revision, context_window, device
    )


def _verification_generator(
    model: str,
    model_path: Path | None,
    revision: str,
    context_window: int,
    device: str,
):
    if model_path is None:
        return generator_registry().create(model)
    if model != "huggingface-local":
        raise typer.BadParameter("--model-path requires --model huggingface-local")
    from tokencheck.generation.huggingface import HuggingFaceLocalGenerator

    return HuggingFaceLocalGenerator(model_path, revision, context_window, device)


@app.command("init")
def initialize(root: RootOption = Path("var")) -> None:
    """Initialize the local database and artifact directory."""
    paths = RuntimePaths(root.resolve())
    InteractionRepository(paths.database).initialize()
    paths.artifacts.mkdir(parents=True, exist_ok=True)
    typer.echo(f"initialized {paths.root}")


@app.command()
def doctor(root: RootOption = Path("var")) -> None:
    """Report local capabilities without contacting remote services."""
    paths = RuntimePaths(root.resolve())
    report = {
        "tokencheck_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "runtime_root": str(paths.root),
        "database_exists": paths.database.exists(),
        "registered_models": generator_registry().names(),
        "registered_tokenizers": tokenizer_registry().names(),
        "optional_dependencies": {
            "torch": find_spec("torch") is not None,
            "transformers": find_spec("transformers") is not None,
        },
        "network_required": False,
    }
    typer.echo(json.dumps(report, indent=2, sort_keys=True))


@hardware_app.command("inspect")
def hardware_inspect(
    inspected_path: Annotated[
        Path, typer.Option("--path", exists=True, file_okay=False)
    ] = Path("."),
    output_path: Annotated[
        Path | None, typer.Option("--output", dir_okay=False)
    ] = None,
) -> None:
    """Report local CPU, memory, disk, and supported accelerator capacity."""
    report = inspect_hardware(inspected_path)
    payload = report.model_dump_json(indent=2) + "\n"
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload, encoding="utf-8")
    typer.echo(payload, nl=False)


@models_app.command("list")
def list_models() -> None:
    """List built-in local model adapters."""
    for name in generator_registry().names():
        typer.echo(name)


@models_app.command("qualify")
def qualify_model(
    candidate_path: Annotated[
        Path, typer.Option("--candidate", exists=True, dir_okay=False)
    ],
    hardware_path: Annotated[
        Path, typer.Option("--hardware", exists=True, dir_okay=False)
    ],
    output_path: Annotated[Path, typer.Option("--output", dir_okay=False)],
) -> None:
    """Qualify manually provisioned model assets against local capacity."""
    candidate = ModelCandidate.model_validate_json(candidate_path.read_text(encoding="utf-8"))
    hardware = HardwareReport.model_validate_json(hardware_path.read_text(encoding="utf-8"))
    report = qualify_model_candidate(candidate, hardware)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    typer.echo(report.model_dump_json(indent=2))
    if not report.compatible:
        raise typer.Exit(1)


@models_app.command("benchmark")
def benchmark_model(
    suite_path: Annotated[Path, typer.Option("--suite", exists=True, dir_okay=False)],
    output_path: Annotated[Path, typer.Option("--output", dir_okay=False)],
    benchmark_id: Annotated[str, typer.Option("--benchmark-id")],
    root: RootOption = Path("var"),
    model: Annotated[str, typer.Option("--model")] = "echo",
    model_path: Annotated[
        Path | None, typer.Option("--model-path", exists=True, file_okay=False)
    ] = None,
    qualification_path: Annotated[
        Path | None, typer.Option("--qualification", exists=True, dir_okay=False)
    ] = None,
    revision: Annotated[str, typer.Option("--revision")] = "local",
    context_window: Annotated[int, typer.Option("--context-window", min=1)] = 8192,
    device: Annotated[str, typer.Option("--device")] = "cpu",
    max_new_tokens: Annotated[int, typer.Option("--max-new-tokens", min=1)] = 128,
    repetitions: Annotated[int, typer.Option("--repetitions", min=1)] = 1,
) -> None:
    """Benchmark a qualified local model on a frozen local prompt suite."""
    if model_path is not None:
        if qualification_path is None:
            raise typer.BadParameter("--qualification is required with --model-path")
        qualification = ModelQualificationReport.model_validate_json(
            qualification_path.read_text(encoding="utf-8")
        )
        if Path(qualification.candidate.local_path).resolve() != model_path.resolve():
            raise typer.BadParameter("qualification references a different model path")
        if qualification.candidate.revision != revision:
            raise typer.BadParameter("qualification references a different model revision")
        failures = verify_qualified_assets(qualification)
        if failures:
            raise typer.BadParameter("; ".join(failures))
    elif qualification_path is not None:
        raise typer.BadParameter("--qualification requires --model-path")
    cases: list[BenchmarkCase] = []
    with suite_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                cases.append(BenchmarkCase.model_validate_json(line))
            except Exception as error:
                raise typer.BadParameter(
                    f"invalid benchmark case at line {line_number}: {error}"
                ) from error
    orchestrator = _orchestrator(
        root, model, model_path, revision, context_window, device
    )
    report = run_benchmark(
        orchestrator,
        tuple(cases),
        GenerationParameters(max_new_tokens=max_new_tokens),
        benchmark_id,
        repetitions,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    typer.echo(report.model_dump_json(indent=2))
    if report.failures:
        raise typer.Exit(1)


@tokens_app.command("inspect")
def inspect_tokens(
    prompt: Annotated[str, typer.Option("--prompt", help="User prompt to tokenize.")],
    system: Annotated[str | None, typer.Option("--system")] = None,
    tokenizer_name: Annotated[str, typer.Option("--tokenizer")] = "byte-chat-v1",
) -> None:
    """Inspect exact tokens for a locally registered tokenizer."""
    tokenizer = tokenizer_registry().create(tokenizer_name)
    encoding = tokenizer.encode_prompt(_messages(prompt, system))
    result = {
        "tokenizer": tokenizer.identity.model_dump(mode="json"),
        "serialized_text": encoding.serialized_text,
        "token_ids": encoding.token_ids,
        "serialized_input_tokens": len(encoding.token_ids),
        "user_text_tokens": encoding.user_text_tokens,
        "system_tokens": encoding.system_tokens,
        "history_tokens": encoding.history_tokens,
        "special_tokens": encoding.special_tokens,
        "context_window": tokenizer.context_window,
    }
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


@tokens_app.command("capture-fixture")
def capture_token_fixture(
    prompt: Annotated[str, typer.Option("--prompt")],
    fixture_id: Annotated[str, typer.Option("--fixture-id")],
    reviewed_by: Annotated[str, typer.Option("--reviewed-by")],
    output_path: Annotated[Path, typer.Option("--output")],
    system: Annotated[str | None, typer.Option("--system")] = None,
    model: Annotated[str, typer.Option("--model")] = "echo",
    model_path: Annotated[Path | None, typer.Option("--model-path", exists=True, file_okay=False)] = None,
    revision: Annotated[str, typer.Option("--revision")] = "local",
    context_window: Annotated[int, typer.Option("--context-window", min=1)] = 8192,
    device: Annotated[str, typer.Option("--device")] = "cpu",
) -> None:
    """Capture a reviewer-attributed golden token fixture from a local model."""
    generator = _verification_generator(model, model_path, revision, context_window, device)
    fixture = capture_fixture(fixture_id, _messages(prompt, system), generator, reviewed_by)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as stream:
        stream.write(fixture.model_dump_json() + "\n")
    typer.echo(fixture.model_dump_json(indent=2))


@tokens_app.command("verify-fixtures")
def verify_token_fixture_file(
    fixture_path: Annotated[Path, typer.Option("--fixtures", exists=True, dir_okay=False)],
    model: Annotated[str, typer.Option("--model")] = "echo",
    model_path: Annotated[Path | None, typer.Option("--model-path", exists=True, file_okay=False)] = None,
    revision: Annotated[str, typer.Option("--revision")] = "local",
    context_window: Annotated[int, typer.Option("--context-window", min=1)] = 8192,
    device: Annotated[str, typer.Option("--device")] = "cpu",
) -> None:
    """Verify golden token fixtures against the IDs consumed by a local model."""
    with fixture_path.open(encoding="utf-8") as stream:
        fixtures = tuple(
            TokenGoldenFixture.model_validate_json(line) for line in stream if line.strip()
        )
    generator = _verification_generator(model, model_path, revision, context_window, device)
    report = verify_token_fixtures(generator, fixtures)
    typer.echo(report.model_dump_json(indent=2))
    if not report.passed:
        raise typer.Exit(1)


@app.command()
def interact(
    prompt: Annotated[str, typer.Option("--prompt", help="User prompt.")],
    root: RootOption = Path("var"),
    system: Annotated[str | None, typer.Option("--system")] = None,
    model: Annotated[str, typer.Option("--model")] = "echo",
    model_path: Annotated[
        Path | None,
        typer.Option("--model-path", exists=True, file_okay=False, help="Local HF assets."),
    ] = None,
    revision: Annotated[str, typer.Option("--revision")] = "local",
    context_window: Annotated[int, typer.Option("--context-window", min=1)] = 8192,
    device: Annotated[str, typer.Option("--device")] = "cpu",
    request_id: Annotated[str | None, typer.Option("--request-id")] = None,
    max_new_tokens: Annotated[int, typer.Option("--max-new-tokens", min=1)] = 512,
) -> None:
    """Run and persist one local interaction."""
    orchestrator = _orchestrator(
        root, model, model_path, revision, context_window, device
    )
    record = orchestrator.run(
        _messages(prompt, system),
        parameters=GenerationParameters(max_new_tokens=max_new_tokens),
        client_request_id=request_id,
    )
    typer.echo(record.model_dump_json(indent=2))


def _parse_batch_record(data: dict[str, Any]) -> tuple[tuple[Message, ...], str | None]:
    if "messages" in data:
        messages = tuple(Message.model_validate(item) for item in data["messages"])
    elif "prompt" in data:
        messages = _messages(str(data["prompt"]), data.get("system"))
    else:
        raise ValueError("batch record requires 'prompt' or 'messages'")
    return messages, data.get("request_id")


def _read_evidence(path: Path) -> tuple[EvidenceDocument, ...]:
    with path.open(encoding="utf-8") as stream:
        return tuple(
            EvidenceDocument.model_validate_json(line)
            for line in stream
            if line.strip()
        )


@app.command()
def generate(
    input_path: Annotated[Path, typer.Option("--input", exists=True, dir_okay=False)],
    output_path: Annotated[Path, typer.Option("--output", dir_okay=False)],
    root: RootOption = Path("var"),
    model: Annotated[str, typer.Option("--model")] = "echo",
    model_path: Annotated[
        Path | None,
        typer.Option("--model-path", exists=True, file_okay=False, help="Local HF assets."),
    ] = None,
    revision: Annotated[str, typer.Option("--revision")] = "local",
    context_window: Annotated[int, typer.Option("--context-window", min=1)] = 8192,
    device: Annotated[str, typer.Option("--device")] = "cpu",
    max_new_tokens: Annotated[int, typer.Option("--max-new-tokens", min=1)] = 512,
) -> None:
    """Generate and persist responses for local JSONL input."""
    orchestrator = _orchestrator(
        root, model, model_path, revision, context_window, device
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with input_path.open(encoding="utf-8") as source, output_path.open(
        "w", encoding="utf-8"
    ) as destination:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            data = json.loads(line)
            messages, supplied_id = _parse_batch_record(data)
            derived_id = "batch-" + sha256_text(f"{input_path.resolve()}:{line_number}:{line}")
            record = orchestrator.run(
                messages,
                parameters=GenerationParameters(max_new_tokens=max_new_tokens),
                client_request_id=supplied_id or derived_id,
            )
            destination.write(record.model_dump_json() + "\n")
            written += 1
    typer.echo(f"wrote {written} interactions to {output_path}", err=True)


@app.command()
def show(
    interaction_id: Annotated[str, typer.Argument(help="Interaction UUID.")],
    root: RootOption = Path("var"),
) -> None:
    """Show one persisted interaction."""
    repository = InteractionRepository(RuntimePaths(root.resolve()).database)
    repository.initialize()
    record = repository.get(interaction_id)
    if record is None:
        typer.echo(f"interaction not found: {interaction_id}", err=True)
        raise typer.Exit(1)
    typer.echo(record.model_dump_json(indent=2))


@app.command()
def evaluate(
    interaction_id: Annotated[str, typer.Argument(help="Stored interaction UUID.")],
    evidence_path: Annotated[
        Path, typer.Option("--evidence", exists=True, dir_okay=False, help="Local evidence JSONL.")
    ],
    root: RootOption = Path("var"),
) -> None:
    """Evaluate one interaction against explicitly supplied local evidence."""
    repository = InteractionRepository(RuntimePaths(root.resolve()).database)
    repository.initialize()
    interaction = repository.get(interaction_id)
    if interaction is None:
        typer.echo(f"interaction not found: {interaction_id}", err=True)
        raise typer.Exit(1)
    artifacts = ArtifactStore(RuntimePaths(root.resolve()).artifacts)
    evaluation = EvaluationPipeline(artifacts).evaluate(
        interaction, _read_evidence(evidence_path)
    )
    repository.save_evaluation(evaluation)
    typer.echo(evaluation.model_dump_json(indent=2))


@dataset_app.command("build")
def build_dataset(
    input_path: Annotated[Path, typer.Option("--input", exists=True, dir_okay=False)],
    output_dir: Annotated[Path, typer.Option("--output")],
    name: Annotated[str, typer.Option("--name")],
    version: Annotated[str, typer.Option("--version")],
    max_per_source: Annotated[int, typer.Option("--max-per-source", min=1)] = 10_000,
) -> None:
    """Build a checksummed, source-isolated local dataset release."""
    builder = DatasetBuilder(max_records_per_source=max_per_source)
    release = builder.build(builder.load_jsonl(input_path), output_dir, name, version)
    typer.echo(release.model_dump_json(indent=2))


@dataset_app.command("synthesize")
def synthesize_dataset(
    input_path: Annotated[Path, typer.Option("--input", exists=True, dir_okay=False)],
    output_path: Annotated[Path, typer.Option("--output")],
) -> None:
    """Generate transparent local synthetic error variants from source JSONL."""
    records = DatasetBuilder().load_jsonl(input_path)
    variants = tuple(variant for record in records for variant in generate_corruptions(record))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(record.model_dump_json() + "\n" for record in variants), encoding="utf-8"
    )
    typer.echo(f"wrote {len(variants)} synthetic records to {output_path}")


@training_app.command("export")
def export_training(
    dataset_manifest: Annotated[Path, typer.Option("--dataset-manifest", exists=True, dir_okay=False)],
    output_dir: Annotated[Path, typer.Option("--output")],
    name: Annotated[str, typer.Option("--name")],
    version: Annotated[str, typer.Option("--version")],
    milestone_registry: Annotated[Path, typer.Option("--milestone-registry")] = Path("var/milestones"),
    max_completion_tokens: Annotated[int, typer.Option("--max-completion-tokens", min=1)] = 2048,
) -> None:
    """Export checksummed records from a frozen dataset release."""
    release = DatasetRelease.model_validate_json(dataset_manifest.read_text(encoding="utf-8"))
    training_release = TrainingDatasetBuilder(max_completion_tokens).build(
        release,
        dataset_manifest.parent,
        dataset_manifest,
        MilestoneRegistry(milestone_registry),
        output_dir,
        name,
        version,
    )
    typer.echo(training_release.model_dump_json(indent=2))


@training_app.command("dry-run")
def training_dry_run(
    config_path: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)],
    active_model_dir: Annotated[Path | None, typer.Option("--active-model-dir")] = None,
) -> None:
    """Validate a local training configuration without loading or modifying weights."""
    config = TrainingRunConfig.model_validate_json(config_path.read_text(encoding="utf-8"))
    report = validate_dry_run(config, active_model_dir)
    typer.echo(json.dumps(report, indent=2, sort_keys=True))


@training_app.command("run")
def training_run(
    config_path: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)],
    active_model_dir: Annotated[Path | None, typer.Option("--active-model-dir")] = None,
) -> None:
    """Execute an explicitly enabled, offline local SFT or DPO training run."""
    config = TrainingRunConfig.model_validate_json(config_path.read_text(encoding="utf-8"))
    result = execute_training(config, active_model_dir)
    typer.echo(result.model_dump_json(indent=2))


@app.command()
def baseline(
    output_path: Annotated[
        Path | None, typer.Option("--output", dir_okay=False, help="Optional Markdown report.")
    ] = None,
    root: RootOption = Path("var"),
    model_name: Annotated[
        str | None, typer.Option("--model-name", help="Filter by persisted model identity.")
    ] = None,
) -> None:
    """Summarize stored interactions for one local model."""
    repository = InteractionRepository(RuntimePaths(root.resolve()).database)
    repository.initialize()
    try:
        report = markdown_report(summarize(repository.list_records(model_name)))
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")
    typer.echo(report)


@app.command("monitor")
def monitor_report(root: RootOption = Path("var")) -> None:
    """Print privacy-safe aggregate metrics from the local ledger."""
    repository = InteractionRepository(RuntimePaths(root.resolve()).database)
    repository.initialize()
    report = build_report(
        repository.list_records(),
        repository.list_evaluations(),
        repository.list_failures(),
    )
    typer.echo(report.model_dump_json(indent=2))


@deployment_app.command("register")
def register_candidate(
    candidate_id: Annotated[str, typer.Option("--candidate-id")],
    artifact: Annotated[list[Path], typer.Option("--artifact", exists=True, dir_okay=False)],
    model_name: Annotated[str, typer.Option("--model-name")],
    model_revision: Annotated[str, typer.Option("--model-revision")],
    run_hash: Annotated[str, typer.Option("--run-hash")],
    evaluation_hash: Annotated[str, typer.Option("--evaluation-hash")],
    promotion_hash: Annotated[str, typer.Option("--promotion-hash")],
    environment_hash: Annotated[str, typer.Option("--environment-hash")],
    registry_root: Annotated[Path, typer.Option("--registry-root")] = Path("var/deployment"),
) -> None:
    """Register immutable metadata for a local candidate and its artifacts."""
    registry = LocalDeploymentRegistry(registry_root)
    manifest = registry.register(
        candidate_id,
        ModelIdentity(
            name=model_name,
            revision=model_revision,
            runtime="local",
            runtime_version=__version__,
        ),
        tuple(artifact),
        run_hash,
        evaluation_hash,
        promotion_hash,
        environment_hash,
    )
    typer.echo(manifest.model_dump_json(indent=2))


@deployment_app.command("verify")
def verify_candidate(
    candidate_id: Annotated[str, typer.Argument()],
    registry_root: Annotated[Path, typer.Option("--registry-root")] = Path("var/deployment"),
) -> None:
    """Verify all registered local artifacts against their checksums."""
    verified = LocalDeploymentRegistry(registry_root).verify(candidate_id)
    typer.echo(json.dumps({"candidate_id": candidate_id, "verified": verified}))
    if not verified:
        raise typer.Exit(1)


@deployment_app.command("activate")
def activate_candidate(
    candidate_id: Annotated[str, typer.Argument()],
    approved_by: Annotated[str, typer.Option("--approved-by")],
    reason: Annotated[str, typer.Option("--reason")],
    mode: Annotated[DeploymentMode, typer.Option("--mode")] = DeploymentMode.ACTIVE,
    registry_root: Annotated[Path, typer.Option("--registry-root")] = Path("var/deployment"),
) -> None:
    """Explicitly activate or canary a verified candidate."""
    record = LocalDeploymentRegistry(registry_root).activate(
        candidate_id, approved_by, reason, mode
    )
    typer.echo(record.model_dump_json(indent=2))


@deployment_app.command("rollback")
def rollback_candidate(
    approved_by: Annotated[str, typer.Option("--approved-by")],
    reason: Annotated[str, typer.Option("--reason")],
    registry_root: Annotated[Path, typer.Option("--registry-root")] = Path("var/deployment"),
) -> None:
    """Explicitly roll back to the verified previous local candidate."""
    record = LocalDeploymentRegistry(registry_root).rollback(approved_by, reason)
    typer.echo(record.model_dump_json(indent=2))


@deployment_app.command("status")
def deployment_status(
    registry_root: Annotated[Path, typer.Option("--registry-root")] = Path("var/deployment"),
) -> None:
    typer.echo(json.dumps({
        "active_candidate_id": LocalDeploymentRegistry(registry_root).current_candidate_id()
    }, indent=2))


@audit_app.command("select")
def select_audit_records(
    input_path: Annotated[Path, typer.Option("--input", exists=True, dir_okay=False)],
    output_path: Annotated[Path, typer.Option("--output")],
    limit: Annotated[int, typer.Option("--limit", min=1)],
    minimum_age_hours: Annotated[int, typer.Option("--minimum-age-hours", min=0)] = 24,
    max_per_source: Annotated[int, typer.Option("--max-per-source", min=1)] = 20,
    max_per_generator: Annotated[int, typer.Option("--max-per-generator", min=1)] = 50,
) -> None:
    """Select delayed, bounded high-value records for human audit."""
    from datetime import timedelta

    with input_path.open(encoding="utf-8") as stream:
        candidates = tuple(
            SelectionCandidate.model_validate_json(line) for line in stream if line.strip()
        )
    policy = AuditSelectionPolicy(
        minimum_age=timedelta(hours=minimum_age_hours),
        max_per_source=max_per_source,
        max_per_generator=max_per_generator,
    )
    selected = policy.select(candidates, limit)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(item.model_dump_json() + "\n" for item in selected), encoding="utf-8"
    )
    typer.echo(json.dumps({"selected": len(selected), "output": str(output_path)}, indent=2))


@cycle_app.command("create")
def create_cycle(
    cycle_id: Annotated[str, typer.Argument()],
    actor: Annotated[str, typer.Option("--actor")],
    reason: Annotated[str, typer.Option("--reason")],
    cycles_root: Annotated[Path, typer.Option("--cycles-root")] = Path("var/cycles"),
) -> None:
    state = LearningCycleRegistry(cycles_root).create(cycle_id, actor, reason)
    typer.echo(state.model_dump_json(indent=2))


@cycle_app.command("status")
def cycle_status(
    cycle_id: Annotated[str, typer.Argument()],
    cycles_root: Annotated[Path, typer.Option("--cycles-root")] = Path("var/cycles"),
) -> None:
    registry = LearningCycleRegistry(cycles_root)
    typer.echo(json.dumps({
        "state": registry.load(cycle_id).model_dump(mode="json"),
        "events": [event.model_dump(mode="json") for event in registry.events(cycle_id)],
    }, ensure_ascii=False, indent=2))


@cycle_app.command("advance")
def advance_cycle(
    cycle_id: Annotated[str, typer.Argument()],
    stage: Annotated[CycleStage, typer.Option("--stage")],
    actor: Annotated[str, typer.Option("--actor")],
    reason: Annotated[str, typer.Option("--reason")],
    evidence_path: Annotated[
        Path, typer.Option("--evidence", exists=True, dir_okay=False)
    ],
    cycles_root: Annotated[Path, typer.Option("--cycles-root")] = Path("var/cycles"),
) -> None:
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    state = LearningCycleRegistry(cycles_root).advance(
        cycle_id, stage, actor, reason, evidence
    )
    typer.echo(state.model_dump_json(indent=2))


@milestone_app.command("evidence")
def submit_milestone_evidence(
    milestone: Annotated[Milestone, typer.Argument()],
    artifact: Annotated[list[Path], typer.Option("--artifact", exists=True, dir_okay=False)],
    summary: Annotated[str, typer.Option("--summary")],
    submitted_by: Annotated[str, typer.Option("--submitted-by")],
    registry_root: Annotated[Path, typer.Option("--registry-root")] = Path("var/milestones"),
) -> None:
    evidence = MilestoneRegistry(registry_root).submit_evidence(
        milestone, tuple(artifact), summary, submitted_by
    )
    typer.echo(evidence.model_dump_json(indent=2))


@milestone_app.command("approve")
def approve_milestone(
    milestone: Annotated[Milestone, typer.Argument()],
    evidence_id: Annotated[str, typer.Option("--evidence-id")],
    role: Annotated[str, typer.Option("--role")],
    actor: Annotated[str, typer.Option("--actor")],
    decision: Annotated[str, typer.Option("--decision")],
    registry_root: Annotated[Path, typer.Option("--registry-root")] = Path("var/milestones"),
) -> None:
    approval = MilestoneRegistry(registry_root).approve(
        milestone, evidence_id, role, actor, decision
    )
    typer.echo(approval.model_dump_json(indent=2))


@milestone_app.command("status")
def milestone_status(
    milestone: Annotated[Milestone | None, typer.Argument()] = None,
    registry_root: Annotated[Path, typer.Option("--registry-root")] = Path("var/milestones"),
) -> None:
    registry = MilestoneRegistry(registry_root)
    milestones = (milestone,) if milestone else tuple(Milestone)
    typer.echo(json.dumps(
        [registry.report(item).model_dump(mode="json") for item in milestones], indent=2
    ))


@annotation_app.command("add")
def add_annotation(
    input_path: Annotated[Path, typer.Option("--input", exists=True, dir_okay=False)],
    annotation_root: Annotated[Path, typer.Option("--annotation-root")] = Path("var/annotations"),
) -> None:
    annotation = HumanClaimAnnotation.model_validate_json(input_path.read_text(encoding="utf-8"))
    typer.echo(AnnotationStore(annotation_root).add_annotation(annotation).model_dump_json(indent=2))


@annotation_app.command("adjudicate")
def adjudicate_annotation(
    input_path: Annotated[Path, typer.Option("--input", exists=True, dir_okay=False)],
    annotation_root: Annotated[Path, typer.Option("--annotation-root")] = Path("var/annotations"),
) -> None:
    adjudication = AdjudicatedClaim.model_validate_json(input_path.read_text(encoding="utf-8"))
    typer.echo(AnnotationStore(annotation_root).add_adjudication(adjudication).model_dump_json(indent=2))


@annotation_app.command("agreement")
def annotation_agreement(
    annotation_root: Annotated[Path, typer.Option("--annotation-root")] = Path("var/annotations"),
) -> None:
    store = AnnotationStore(annotation_root)
    typer.echo(agreement_report(store.list_annotations()).model_dump_json(indent=2))


@annotation_app.command("calibrate")
def calibrate_evaluator(
    predictions_path: Annotated[Path, typer.Option("--predictions", exists=True, dir_okay=False)],
    config_path: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)],
    annotation_root: Annotated[Path, typer.Option("--annotation-root")] = Path("var/annotations"),
) -> None:
    store = AnnotationStore(annotation_root)
    with predictions_path.open(encoding="utf-8") as stream:
        predictions = tuple(
            EvaluatorPrediction.model_validate_json(line) for line in stream if line.strip()
        )
    config = CalibrationGateConfig.model_validate_json(config_path.read_text(encoding="utf-8"))
    report = evaluate_calibration_gate(
        predictions,
        store.list_adjudications(),
        agreement_report(store.list_annotations()),
        config,
    )
    typer.echo(report.model_dump_json(indent=2))
    if not report.passed:
        raise typer.Exit(1)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
