# ADR 0001: Local-only execution without APIs

## Status

Accepted.

## Decision

Generation, tokenization, evaluation, storage, reporting, and training run
locally. The product exposes CLI and in-process interfaces only. It does not
use hosted model APIs, expose an HTTP API, download assets at runtime, or emit
remote telemetry.

Optional model adapters must accept local paths, use offline loading flags, and
fail clearly if assets or dependencies are absent.

## Consequences

Experiments are reproducible and do not disclose prompts to third parties.
Users must provision licensed model and dataset artifacts explicitly. Hardware
capacity constrains available target and evaluator models.
