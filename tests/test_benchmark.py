from pathlib import Path

import pytest

from tokencheck.artifacts import ArtifactStore
from tokencheck.benchmark import BenchmarkCase, run_benchmark
from tokencheck.domain import GenerationParameters, Message
from tokencheck.generation.echo import EchoGenerator
from tokencheck.orchestrator import InteractionOrchestrator
from tokencheck.storage.repository import InteractionRepository


def orchestrator(tmp_path: Path) -> InteractionOrchestrator:
    repository = InteractionRepository(tmp_path / "db.sqlite3")
    repository.initialize()
    return InteractionOrchestrator(
        repository, ArtifactStore(tmp_path / "artifacts"), EchoGenerator()
    )


def cases() -> tuple[BenchmarkCase, ...]:
    return (
        BenchmarkCase(
            case_id="plain",
            messages=(Message(role="user", content="hello"),),
            task="instruction_following",
            language="en",
            domain="general",
        ),
        BenchmarkCase(
            case_id="unicode",
            messages=(Message(role="user", content="café 🚀"),),
            task="token_stress",
            language="multilingual",
            domain="general",
            risk="medium",
        ),
    )


def test_benchmark_records_tokens_latency_throughput_and_slices(tmp_path: Path) -> None:
    report = run_benchmark(
        orchestrator(tmp_path),
        cases(),
        GenerationParameters(max_new_tokens=32),
        "fixture",
        repetitions=2,
    )

    assert report.generated == 4
    assert report.failures == 0
    assert report.total_input_tokens > 0
    assert report.total_output_tokens > 0
    assert report.p95_latency_ms >= report.median_latency_ms
    assert report.process_peak_rss_bytes is None or report.process_peak_rss_bytes > 0
    assert {result.language for result in report.results} == {"en", "multilingual"}
    assert all(result.response_sha256 for result in report.results)
    assert all(result.interaction_id for result in report.results)


def test_benchmark_replay_is_idempotent(tmp_path: Path) -> None:
    service = orchestrator(tmp_path)
    first = run_benchmark(
        service, cases(), GenerationParameters(max_new_tokens=16), "repeatable"
    )
    second = run_benchmark(
        service, cases(), GenerationParameters(max_new_tokens=16), "repeatable"
    )

    assert [item.interaction_id for item in first.results] == [
        item.interaction_id for item in second.results
    ]
    assert first.suite_hash == second.suite_hash


def test_benchmark_rejects_duplicate_case_ids(tmp_path: Path) -> None:
    duplicated = (cases()[0], cases()[0])
    with pytest.raises(ValueError, match="case IDs"):
        run_benchmark(
            orchestrator(tmp_path),
            duplicated,
            GenerationParameters(),
            "invalid",
        )
