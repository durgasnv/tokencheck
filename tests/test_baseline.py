from pathlib import Path

from tokencheck.artifacts import ArtifactStore
from tokencheck.baseline import markdown_report, summarize
from tokencheck.domain import Message
from tokencheck.generation.echo import EchoGenerator
from tokencheck.orchestrator import InteractionOrchestrator
from tokencheck.storage.repository import InteractionRepository


def test_baseline_summarizes_records(tmp_path: Path) -> None:
    repository = InteractionRepository(tmp_path / "db.sqlite3")
    repository.initialize()
    service = InteractionOrchestrator(
        repository, ArtifactStore(tmp_path / "artifacts"), EchoGenerator()
    )
    service.run((Message(role="user", content="one"),), client_request_id="one")
    service.run((Message(role="user", content="two"),), client_request_id="two")

    summary = summarize(repository.list_records())
    report = markdown_report(summary)

    assert summary.interactions == 2
    assert summary.total_tokens == summary.input_tokens + summary.output_tokens
    assert "# Baseline report" in report
    assert "does not claim correctness" in report
