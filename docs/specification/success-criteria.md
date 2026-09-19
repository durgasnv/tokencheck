# Phase 0–3 success criteria

## Specification gate (M0)

- Hallucination, groundedness, correctness, and quality are distinct.
- Annotation and evaluation rubrics are versioned.
- No hosted or HTTP API is part of the runtime.
- Human validation remains required for evaluator calibration.

## Data-foundation gate

- Interaction records validate against typed schemas.
- Database migrations are repeatable.
- Raw interactions are append-only.
- Artifacts use content-derived names and verified hashes.
- JSON serialization round trips without losing identifiers or metadata.

## Token-measurement gate (M1)

- Tokenizer identity and chat-template hash are stored.
- Input counts include role/control and generation-prompt tokens.
- Counts match the token IDs consumed by the local reference generator.
- Unicode, emoji, multilingual, multi-turn, and truncation cases are tested.
- Unsupported external model assets fail locally rather than downloading.

## Baseline-generation gate

- Local interactive and JSONL batch generation work without network access.
- Idempotency prevents duplicate persisted interactions.
- Every stored response has model, tokenizer, generation, token, timing, and
  workflow provenance.
- A deterministic replay and baseline report can be produced.
- Real target-model selection remains pending until approved local weights and
  compatible runtime dependencies are provisioned.
