from __future__ import annotations

from tokencheck.continuous.models import CalibrationSnapshot


def evaluator_drift(
    baseline: CalibrationSnapshot,
    current: CalibrationSnapshot,
    max_brier_increase: float = 0.03,
    max_ece_increase: float = 0.03,
    max_agreement_drop: float = 0.05,
) -> tuple[str, ...]:
    if baseline.evaluator_name != current.evaluator_name:
        return ("evaluator identity changed",)
    violations: list[str] = []
    if current.brier_score - baseline.brier_score > max_brier_increase:
        violations.append("brier score increased beyond threshold")
    if current.expected_calibration_error - baseline.expected_calibration_error > max_ece_increase:
        violations.append("calibration error increased beyond threshold")
    if baseline.human_agreement - current.human_agreement > max_agreement_drop:
        violations.append("human agreement dropped beyond threshold")
    return tuple(violations)
