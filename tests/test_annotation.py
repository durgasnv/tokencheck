from pathlib import Path

import pytest

from tokencheck.annotation.calibration import evaluate_calibration_gate
from tokencheck.annotation.models import (
    AdjudicatedClaim,
    CalibrationGateConfig,
    EvaluatorPrediction,
    HumanClaimAnnotation,
)
from tokencheck.annotation.reliability import agreement_report
from tokencheck.annotation.store import AnnotationStore
from tokencheck.domain import ClaimLabel


def annotation(claim: str, annotator: str, label: ClaimLabel) -> HumanClaimAnnotation:
    return HumanClaimAnnotation(
        sample_id="sample", claim_id=claim, annotator_id=annotator,
        label=label, confidence=0.9,
    )


def test_store_requires_independent_annotators_for_adjudication(tmp_path: Path) -> None:
    store = AnnotationStore(tmp_path / "annotations")
    first = store.add_annotation(annotation("claim", "a", ClaimLabel.SUPPORTED))
    second = store.add_annotation(annotation("claim", "b", ClaimLabel.SUPPORTED))
    adjudicated = AdjudicatedClaim(
        sample_id="sample", claim_id="claim",
        source_annotation_ids=(first.annotation_id, second.annotation_id),
        final_label=ClaimLabel.SUPPORTED, evidence_ids=("evidence",),
        adjudicator_id="lead", rationale="both labels match evidence",
    )
    assert store.add_adjudication(adjudicated) == adjudicated
    assert store.list_adjudications() == (adjudicated,)


def test_annotator_cannot_vote_twice_on_claim(tmp_path: Path) -> None:
    store = AnnotationStore(tmp_path / "annotations")
    store.add_annotation(annotation("claim", "a", ClaimLabel.SUPPORTED))
    with pytest.raises(ValueError, match="already labeled"):
        store.add_annotation(annotation("claim", "a", ClaimLabel.CONTRADICTED))


def test_agreement_and_calibration_gate_pass_perfect_fixture() -> None:
    annotations = (
        annotation("one", "a", ClaimLabel.CONTRADICTED),
        annotation("one", "b", ClaimLabel.CONTRADICTED),
        annotation("two", "a", ClaimLabel.SUPPORTED),
        annotation("two", "b", ClaimLabel.SUPPORTED),
    )
    agreement = agreement_report(annotations)
    gold = tuple(
        AdjudicatedClaim(
            sample_id="sample", claim_id=claim,
            source_annotation_ids=(annotations[index].annotation_id, annotations[index + 1].annotation_id),
            final_label=label, evidence_ids=("evidence",), adjudicator_id="lead", rationale="fixture",
        )
        for claim, label, index in (
            ("one", ClaimLabel.CONTRADICTED, 0),
            ("two", ClaimLabel.SUPPORTED, 2),
        )
    )
    report = evaluate_calibration_gate(
        (EvaluatorPrediction(claim_id="one", hallucination_probability=1),
         EvaluatorPrediction(claim_id="two", hallucination_probability=0)),
        gold,
        agreement,
        CalibrationGateConfig(minimum_samples=2, maximum_brier_score=0, maximum_ece=0),
    )
    assert agreement.cohens_kappa == 1
    assert report.passed


def test_calibration_gate_rejects_insufficient_gold() -> None:
    report = evaluate_calibration_gate(
        (), (), agreement_report(()), CalibrationGateConfig(minimum_samples=1)
    )
    assert not report.passed
    assert "insufficient adjudicated samples" in report.failures
