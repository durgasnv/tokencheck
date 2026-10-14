import json
from pathlib import Path

import pytest

from tokencheck.artifacts import ArtifactStore
from tokencheck.domain import (
    EvidenceDocument,
    EvaluatorJudgment,
    Message,
    QualityScores,
    TrainingEligibility,
)
from tokencheck.evaluation.consensus import ConsensusPolicy
from tokencheck.evaluation.metrics import brier_score, cohens_kappa, expected_calibration_error
from tokencheck.evaluation.pipeline import EvaluationPipeline
from tokencheck.generation.echo import EchoGenerator
from tokencheck.orchestrator import InteractionOrchestrator
from tokencheck.storage.repository import InteractionRepository


def interaction(tmp_path: Path, prompt: str):
    repository = InteractionRepository(tmp_path / "db.sqlite3")
    repository.initialize()
    orchestrator = InteractionOrchestrator(
        repository, ArtifactStore(tmp_path / "artifacts"), EchoGenerator()
    )
    return repository, orchestrator.run(
        (Message(role="user", content=prompt),), client_request_id=prompt
    )


def test_evaluation_links_claims_to_local_evidence(tmp_path: Path) -> None:
    repository, record = interaction(tmp_path, "Paris is in France.")
    evidence_artifacts = ArtifactStore(tmp_path / "evidence-artifacts")
    evidence = (
        EvidenceDocument(
            evidence_id="geo-1",
            text="Echo: Paris is in France.",
            source="fixture",
            source_version="1",
            authoritative=True,
        ),
    )
    result = EvaluationPipeline(evidence_artifacts).evaluate(record, evidence)
    repository.save_evaluation(result)
    assert result.claims[0].evidence_ids == ("geo-1",)
    assert result.claims[0].label.value == "supported"
    assert result.evidence_artifact_sha256 is not None
    stored_evidence = json.loads(
        evidence_artifacts.get_text(result.evidence_artifact_sha256)
    )
    assert EvidenceDocument.model_validate(stored_evidence[0]) == evidence[0]
    assert repository.list_evaluations() == (result,)


def test_missing_evidence_is_not_labeled_false(tmp_path: Path) -> None:
    _, record = interaction(tmp_path, "Unknown fact.")
    evidence_artifacts = ArtifactStore(tmp_path / "evidence-artifacts")
    result = EvaluationPipeline(evidence_artifacts).evaluate(record, ())
    assert result.claims[0].label.value == "not_enough_information"
    assert evidence_artifacts.get_text(result.evidence_artifact_sha256) == "[]"


def judgment(
    name: str, probability: float, confidence: float = 0.9, family: str | None = None
) -> EvaluatorJudgment:
    scores = QualityScores(
        correctness=3,
        relevance=3,
        completeness=3,
        instruction_following=3,
        factual_support=3,
        style=3,
        appropriate_uncertainty=3,
    )
    return EvaluatorJudgment(
        evaluator_name=name,
        evaluator_family=family or name,
        evaluator_version="1",
        rubric_version="1",
        scores=scores,
        hallucination_probability=probability,
        confidence=confidence,
        feedback="fixture",
    )


def test_consensus_quarantines_disagreement() -> None:
    result = ConsensusPolicy(max_disagreement=0.2).combine(
        (judgment("a", 0.05), judgment("b", 0.95))
    )
    assert result[4] is True
    assert result[6] == TrainingEligibility.QUARANTINED


def test_consensus_requires_independent_evaluator_families_for_silver() -> None:
    correlated = ConsensusPolicy().combine(
        (judgment("a-1", 0.1, family="a"), judgment("a-2", 0.1, family="a"))
    )
    independent = ConsensusPolicy().combine(
        (judgment("a", 0.1), judgment("b", 0.1))
    )

    assert correlated[6] == TrainingEligibility.ANALYSIS_ONLY
    assert independent[6] == TrainingEligibility.SILVER


def test_legacy_judgments_are_not_assumed_independent() -> None:
    first = judgment("legacy-a", 0.1).model_dump(exclude={"evaluator_family"})
    second = judgment("legacy-b", 0.1).model_dump(exclude={"evaluator_family"})
    result = ConsensusPolicy().combine(
        (EvaluatorJudgment.model_validate(first), EvaluatorJudgment.model_validate(second))
    )

    assert result[6] == TrainingEligibility.ANALYSIS_ONLY


def test_reliability_metrics_have_known_values() -> None:
    assert brier_score((0.0, 1.0), (0, 1)) == 0
    assert expected_calibration_error((0.0, 1.0), (0, 1)) == 0
    assert cohens_kappa(("a", "b"), ("a", "b")) == 1
    with pytest.raises(ValueError):
        cohens_kappa((), ())
