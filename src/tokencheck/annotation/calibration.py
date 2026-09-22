from __future__ import annotations

from tokencheck.annotation.models import (
    AdjudicatedClaim,
    AgreementReport,
    CalibrationGateConfig,
    CalibrationGateReport,
    EvaluatorPrediction,
)
from tokencheck.evaluation.metrics import brier_score, expected_calibration_error


def evaluate_calibration_gate(
    predictions: tuple[EvaluatorPrediction, ...],
    gold: tuple[AdjudicatedClaim, ...],
    agreement: AgreementReport,
    config: CalibrationGateConfig,
) -> CalibrationGateReport:
    gold_by_claim = {item.claim_id: item for item in gold}
    if len(gold_by_claim) != len(gold):
        raise ValueError("adjudicated claim IDs must be unique")
    prediction_by_claim = {item.claim_id: item for item in predictions}
    if len(prediction_by_claim) != len(predictions):
        raise ValueError("prediction claim IDs must be unique")
    common = sorted(set(gold_by_claim) & set(prediction_by_claim))
    probabilities = tuple(prediction_by_claim[key].hallucination_probability for key in common)
    labels = tuple(
        int(gold_by_claim[key].final_label in config.positive_labels) for key in common
    )
    brier = brier_score(probabilities, labels) if common else 1.0
    ece = expected_calibration_error(probabilities, labels) if common else 1.0
    failures: list[str] = []
    if len(common) < config.minimum_samples:
        failures.append("insufficient adjudicated samples")
    if brier > config.maximum_brier_score:
        failures.append("brier score exceeds threshold")
    if ece > config.maximum_ece:
        failures.append("expected calibration error exceeds threshold")
    if agreement.cohens_kappa < config.minimum_human_kappa:
        failures.append("human agreement is below threshold")
    return CalibrationGateReport(
        samples=len(common),
        brier_score=brier,
        expected_calibration_error=ece,
        human_kappa=agreement.cohens_kappa,
        passed=not failures,
        failures=tuple(failures),
    )
