from __future__ import annotations

import math
import platform
from datetime import UTC, datetime
from statistics import fmean, median
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tokencheck.domain import GenerationParameters, Message, ModelIdentity, TokenizerIdentity
from tokencheck.hashing import sha256_json
from tokencheck.orchestrator import InteractionOrchestrator


class BenchmarkModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class BenchmarkCase(BenchmarkModel):
    case_id: str
    messages: tuple[Message, ...]
    task: str
    language: str
    domain: str
    risk: Literal["low", "medium", "high"] = "low"

    @model_validator(mode="after")
    def case_is_complete(self) -> "BenchmarkCase":
        required = (self.case_id, self.task, self.language, self.domain)
        if any(not value.strip() for value in required):
            raise ValueError("benchmark case identifiers and slice values are required")
        if not any(message.role == "user" for message in self.messages):
            raise ValueError("benchmark case requires a user message")
        return self


class BenchmarkCaseResult(BenchmarkModel):
    case_id: str
    repetition: int = Field(gt=0)
    task: str
    language: str
    domain: str
    risk: str
    status: Literal["generated", "failed"]
    interaction_id: str | None = None
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    latency_ms: float = Field(ge=0)
    output_tokens_per_second: float = Field(ge=0)
    finish_reason: str | None = None
    response_sha256: str | None = None
    error_type: str | None = None


class BenchmarkReport(BenchmarkModel):
    benchmark_id: str
    suite_hash: str
    model: ModelIdentity
    tokenizer: TokenizerIdentity
    parameters: GenerationParameters
    repetitions: int = Field(gt=0)
    results: tuple[BenchmarkCaseResult, ...]
    generated: int = Field(ge=0)
    failures: int = Field(ge=0)
    total_input_tokens: int = Field(ge=0)
    total_output_tokens: int = Field(ge=0)
    mean_latency_ms: float = Field(ge=0)
    median_latency_ms: float = Field(ge=0)
    p95_latency_ms: float = Field(ge=0)
    mean_output_tokens_per_second: float = Field(ge=0)
    process_peak_rss_bytes: int | None = Field(default=None, ge=0)
    network_required: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def _percentile_95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def _process_peak_rss_bytes() -> int | None:
    try:
        import resource
    except ImportError:
        return None
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak if platform.system() == "Darwin" else peak * 1024


def run_benchmark(
    orchestrator: InteractionOrchestrator,
    cases: tuple[BenchmarkCase, ...],
    parameters: GenerationParameters,
    benchmark_id: str,
    repetitions: int = 1,
) -> BenchmarkReport:
    if not benchmark_id.strip():
        raise ValueError("benchmark ID is required")
    if not cases:
        raise ValueError("benchmark suite requires at least one case")
    if repetitions <= 0:
        raise ValueError("benchmark repetitions must be positive")
    case_ids = [case.case_id for case in cases]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("benchmark case IDs must be unique")
    suite_hash = sha256_json([case.model_dump(mode="json") for case in cases])
    results: list[BenchmarkCaseResult] = []
    for repetition in range(1, repetitions + 1):
        for case in cases:
            request_id = f"benchmark:{benchmark_id}:{suite_hash}:{case.case_id}:{repetition}"
            try:
                record = orchestrator.run(
                    case.messages,
                    parameters=parameters,
                    client_request_id=request_id,
                )
            except Exception as error:
                results.append(BenchmarkCaseResult(
                    case_id=case.case_id,
                    repetition=repetition,
                    task=case.task,
                    language=case.language,
                    domain=case.domain,
                    risk=case.risk,
                    status="failed",
                    input_tokens=0,
                    output_tokens=0,
                    latency_ms=0,
                    output_tokens_per_second=0,
                    error_type=type(error).__name__,
                ))
                continue
            latency_seconds = record.generation.latency_ms / 1000
            throughput = (
                record.tokens.output_tokens / latency_seconds if latency_seconds > 0 else 0.0
            )
            results.append(BenchmarkCaseResult(
                case_id=case.case_id,
                repetition=repetition,
                task=case.task,
                language=case.language,
                domain=case.domain,
                risk=case.risk,
                status="generated",
                interaction_id=str(record.interaction_id),
                input_tokens=record.tokens.serialized_input_tokens,
                output_tokens=record.tokens.output_tokens,
                latency_ms=record.generation.latency_ms,
                output_tokens_per_second=throughput,
                finish_reason=record.generation.finish_reason,
                response_sha256=record.response_artifact_sha256,
            ))
    successful = [result for result in results if result.status == "generated"]
    latencies = [result.latency_ms for result in successful]
    throughputs = [result.output_tokens_per_second for result in successful]
    return BenchmarkReport(
        benchmark_id=benchmark_id,
        suite_hash=suite_hash,
        model=orchestrator.generator.identity,
        tokenizer=orchestrator.generator.tokenizer.identity,
        parameters=parameters,
        repetitions=repetitions,
        results=tuple(results),
        generated=len(successful),
        failures=len(results) - len(successful),
        total_input_tokens=sum(result.input_tokens for result in successful),
        total_output_tokens=sum(result.output_tokens for result in successful),
        mean_latency_ms=fmean(latencies) if latencies else 0,
        median_latency_ms=median(latencies) if latencies else 0,
        p95_latency_ms=_percentile_95(latencies),
        mean_output_tokens_per_second=fmean(throughputs) if throughputs else 0,
        process_peak_rss_bytes=_process_peak_rss_bytes(),
    )
