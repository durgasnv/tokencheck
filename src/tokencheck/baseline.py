from __future__ import annotations

from statistics import fmean

from tokencheck.domain import BaselineSummary, InteractionRecord, ModelIdentity


def summarize(records: tuple[InteractionRecord, ...]) -> BaselineSummary:
    if not records:
        raise ValueError("at least one interaction is required for a baseline")
    model = records[0].model
    if any(record.model != model for record in records):
        raise ValueError("baseline records must use the same model identity")
    successes = tuple(record for record in records if record.status.value == "generated")
    return BaselineSummary(
        model=model,
        interactions=len(records),
        failures=len(records) - len(successes),
        input_tokens=sum(record.tokens.serialized_input_tokens for record in records),
        output_tokens=sum(record.tokens.output_tokens for record in records),
        total_tokens=sum(record.tokens.total_tokens for record in records),
        mean_input_tokens=fmean(
            record.tokens.serialized_input_tokens for record in records
        ),
        mean_output_tokens=fmean(record.tokens.output_tokens for record in records),
        mean_latency_ms=fmean(record.generation.latency_ms for record in records),
    )


def markdown_report(summary: BaselineSummary) -> str:
    return "\n".join(
        (
            "# Baseline report",
            "",
            f"- Model: `{summary.model.name}`",
            f"- Revision: `{summary.model.revision}`",
            f"- Runtime: `{summary.model.runtime} {summary.model.runtime_version}`",
            f"- Interactions: {summary.interactions}",
            f"- Failures: {summary.failures}",
            f"- Input tokens: {summary.input_tokens}",
            f"- Output tokens: {summary.output_tokens}",
            f"- Total tokens: {summary.total_tokens}",
            f"- Mean input tokens: {summary.mean_input_tokens:.2f}",
            f"- Mean output tokens: {summary.mean_output_tokens:.2f}",
            f"- Mean latency (ms): {summary.mean_latency_ms:.3f}",
            f"- Generated at: {summary.generated_at.isoformat()}",
            "",
            "This operational baseline does not claim correctness or hallucination "
            "quality. Those metrics require the phase 4 evidence and calibration work.",
            "",
        )
    )
