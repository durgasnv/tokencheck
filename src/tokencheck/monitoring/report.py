from __future__ import annotations

from statistics import fmean

from pydantic import BaseModel, ConfigDict, Field

from tokencheck.domain import (
    EvaluationRecord,
    FailedInteractionRecord,
    InteractionRecord,
)


class MonitoringReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    interactions: int = Field(ge=0)
    evaluations: int = Field(ge=0)
    failures: int = Field(ge=0)
    truncations: int = Field(ge=0)
    mean_latency_ms: float = Field(ge=0)
    mean_input_tokens: float = Field(ge=0)
    mean_output_tokens: float = Field(ge=0)
    mean_hallucination_probability: float = Field(ge=0, le=1)
    mean_evaluator_disagreement: float = Field(ge=0, le=1)
    abstention_rate: float = Field(ge=0, le=1)


class DriftAlert(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    metric: str
    baseline: float
    current: float
    relative_change: float


def build_report(
    interactions: tuple[InteractionRecord, ...],
    evaluations: tuple[EvaluationRecord, ...],
    failures: tuple[FailedInteractionRecord, ...] = (),
) -> MonitoringReport:
    average = lambda values: fmean(values) if values else 0.0
    return MonitoringReport(
        interactions=len(interactions),
        evaluations=len(evaluations),
        failures=len(failures),
        truncations=sum(record.tokens.truncated for record in interactions),
        mean_latency_ms=average([record.generation.latency_ms for record in interactions]),
        mean_input_tokens=average([record.tokens.serialized_input_tokens for record in interactions]),
        mean_output_tokens=average([record.tokens.output_tokens for record in interactions]),
        mean_hallucination_probability=average(
            [record.hallucination_probability for record in evaluations]
        ),
        mean_evaluator_disagreement=average([record.disagreement for record in evaluations]),
        abstention_rate=(
            sum(record.abstained for record in evaluations) / len(evaluations)
            if evaluations else 0.0
        ),
    )


def compare_reports(
    baseline: MonitoringReport, current: MonitoringReport, threshold: float = 0.2
) -> tuple[DriftAlert, ...]:
    if threshold < 0:
        raise ValueError("drift threshold must be non-negative")
    monitored = (
        "mean_latency_ms", "mean_input_tokens", "mean_output_tokens",
        "mean_hallucination_probability", "mean_evaluator_disagreement", "abstention_rate",
    )
    alerts = []
    for metric in monitored:
        before, after = float(getattr(baseline, metric)), float(getattr(current, metric))
        relative = (after - before) / abs(before) if before else (1.0 if after else 0.0)
        if abs(relative) > threshold:
            alerts.append(DriftAlert(
                metric=metric, baseline=before, current=after, relative_change=relative
            ))
    return tuple(alerts)
