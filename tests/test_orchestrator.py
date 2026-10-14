from pathlib import Path

import pytest

from tokencheck.artifacts import ArtifactStore
from tokencheck.domain import FailureStage, GenerationParameters, Message
from tokencheck.generation.base import LocalGenerator
from tokencheck.generation.echo import EchoGenerator
from tokencheck.orchestrator import InteractionExecutionError, InteractionOrchestrator
from tokencheck.storage.repository import InteractionRepository
from tokencheck.tokenization.byte import ByteChatTokenizer


def build_service(
    tmp_path: Path, generator: LocalGenerator | None = None
) -> tuple[InteractionOrchestrator, InteractionRepository]:
    repository = InteractionRepository(tmp_path / "tokencheck.sqlite3")
    repository.initialize()
    service = InteractionOrchestrator(
        repository, ArtifactStore(tmp_path / "artifacts"), generator or EchoGenerator()
    )
    return service, repository


def test_interaction_is_persisted_with_exact_counts(tmp_path: Path) -> None:
    service, repository = build_service(tmp_path)
    messages = (Message(role="user", content="hello 🚀"),)

    record = service.run(messages, client_request_id="request-1")

    assert record.generation.response == "Echo: hello 🚀"
    assert record.tokens.serialized_input_tokens == len(record.generation.input_token_ids)
    assert record.tokens.output_tokens == len(record.generation.output_token_ids)
    assert record.tokens.tokens_per_second == pytest.approx(
        record.tokens.output_tokens / (record.generation.latency_ms / 1000)
    )
    assert repository.get(str(record.interaction_id)) == record
    assert repository.raw_count() == 1


def test_tool_context_tokens_are_stored_separately(tmp_path: Path) -> None:
    service, repository = build_service(tmp_path)
    record = service.run(
        (
            Message(role="user", content="earlier question"),
            Message(role="assistant", content="earlier answer"),
            Message(role="tool", content="local evidence"),
            Message(role="user", content="current question"),
        ),
        client_request_id="context-counts",
    )

    assert record.tokens.context_tokens == len("local evidence".encode())
    assert record.tokens.history_tokens == len("earlier question".encode()) + len(
        "earlier answer".encode()
    )
    with repository.connect() as connection:
        stored = connection.execute(
            "SELECT context_tokens, tokens_per_second FROM token_measurements "
            "WHERE interaction_id = ?",
            (str(record.interaction_id),),
        ).fetchone()
    assert stored[0] == record.tokens.context_tokens
    assert stored[1] == pytest.approx(record.tokens.tokens_per_second)


def test_idempotent_replay_returns_original_record(tmp_path: Path) -> None:
    service, repository = build_service(tmp_path)
    messages = (Message(role="user", content="same"),)
    first = service.run(messages, client_request_id="stable")
    second = service.run(messages, client_request_id="stable")
    assert first == second
    assert repository.raw_count() == 1


def test_request_id_cannot_be_reused_for_different_data(tmp_path: Path) -> None:
    service, _ = build_service(tmp_path)
    service.run((Message(role="user", content="first"),), client_request_id="stable")
    with pytest.raises(ValueError, match="different interaction data"):
        service.run((Message(role="user", content="second"),), client_request_id="stable")


def test_output_limit_is_recorded(tmp_path: Path) -> None:
    service, _ = build_service(tmp_path)
    record = service.run(
        (Message(role="user", content="abcdef"),),
        GenerationParameters(max_new_tokens=5),
        "limited",
    )
    assert record.generation.finish_reason == "length"
    assert record.tokens.output_tokens <= 5


def test_interaction_rows_are_append_only(tmp_path: Path) -> None:
    service, repository = build_service(tmp_path)
    record = service.run((Message(role="user", content="locked"),), client_request_id="lock")
    with repository.connect() as connection:
        with pytest.raises(Exception, match="append-only"):
            connection.execute(
                "UPDATE interactions SET status = 'changed' WHERE interaction_id = ?",
                (str(record.interaction_id),),
            )


def test_prompt_and_response_artifacts_are_recoverable(tmp_path: Path) -> None:
    service, _ = build_service(tmp_path)
    record = service.run(
        (Message(role="user", content="artifact"),), client_request_id="artifact"
    )
    assert '"content":"artifact"' in service.artifacts.get_text(
        record.prompt_artifact_sha256
    )
    assert service.artifacts.get_text(record.response_artifact_sha256) == "Echo: artifact"


class FailingGenerator(EchoGenerator):
    def generate(self, messages, prompt, parameters):
        raise RuntimeError("local inference failed")


class FailingTokenizer(ByteChatTokenizer):
    def encode_prompt(self, messages):
        raise ValueError("chat template failed")


@pytest.mark.parametrize(
    ("generator", "stage", "message"),
    [
        (FailingGenerator(), FailureStage.GENERATION, "local inference failed"),
        (
            EchoGenerator(FailingTokenizer()),
            FailureStage.TOKENIZATION,
            "chat template failed",
        ),
    ],
)
def test_execution_failures_are_persisted_and_idempotent(
    tmp_path: Path,
    generator: LocalGenerator,
    stage: FailureStage,
    message: str,
) -> None:
    service, repository = build_service(tmp_path, generator)
    messages = (Message(role="user", content="fail once"),)

    with pytest.raises(InteractionExecutionError, match=message) as first:
        service.run(messages, client_request_id="failed-request")
    with pytest.raises(InteractionExecutionError, match=message) as replay:
        service.run(messages, client_request_id="failed-request")

    assert first.value.record.stage == stage
    assert replay.value.record == first.value.record
    assert repository.get_failure_by_request_id("failed-request") == first.value.record
    assert repository.raw_failure_count() == 1
    assert repository.raw_count() == 0


def test_failed_request_id_cannot_be_reused_for_different_data(tmp_path: Path) -> None:
    service, _ = build_service(tmp_path, FailingGenerator())
    with pytest.raises(InteractionExecutionError):
        service.run(
            (Message(role="user", content="first"),),
            client_request_id="failed-request",
        )

    with pytest.raises(ValueError, match="different interaction data"):
        service.run(
            (Message(role="user", content="second"),),
            client_request_id="failed-request",
        )


def test_failure_rows_are_append_only(tmp_path: Path) -> None:
    service, repository = build_service(tmp_path, FailingGenerator())
    with pytest.raises(InteractionExecutionError) as failure:
        service.run(
            (Message(role="user", content="locked failure"),),
            client_request_id="failed-lock",
        )

    with repository.connect() as connection:
        with pytest.raises(Exception, match="append-only"):
            connection.execute(
                "UPDATE interaction_failures SET stage = 'changed' WHERE failure_id = ?",
                (str(failure.value.record.failure_id),),
            )
