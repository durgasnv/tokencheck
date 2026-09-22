from __future__ import annotations

from statistics import fmean

from pydantic import BaseModel, ConfigDict, Field

from tokencheck.domain import GenerationParameters, Message
from tokencheck.generation.base import LocalGenerator


class ReplaySummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model_name: str
    prompts: int = Field(ge=0)
    mean_latency_ms: float = Field(ge=0)
    mean_input_tokens: float = Field(ge=0)
    mean_output_tokens: float = Field(ge=0)


def replay(
    generator: LocalGenerator,
    workloads: tuple[tuple[Message, ...], ...],
    limit: int = 100,
) -> ReplaySummary:
    if limit <= 0 or len(workloads) > limit:
        raise ValueError("workload exceeds the explicit replay limit")
    if not workloads:
        raise ValueError("at least one replay workload is required")
    results = []
    for messages in workloads:
        prompt = generator.tokenizer.encode_prompt(messages)
        results.append(generator.generate(messages, prompt, GenerationParameters()))
    return ReplaySummary(
        model_name=generator.identity.name,
        prompts=len(results),
        mean_latency_ms=fmean(result.latency_ms for result in results),
        mean_input_tokens=fmean(len(result.input_token_ids) for result in results),
        mean_output_tokens=fmean(len(result.output_token_ids) for result in results),
    )
