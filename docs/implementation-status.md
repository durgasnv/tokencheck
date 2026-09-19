# Implementation status

## Phase 0 — Specification

Implemented:

- Hallucination labeling guide.
- Multidimensional response rubric.
- Phase 0–3 success criteria.
- Local-only/no-API and append-only-ledger architecture decisions.

Project-owner approval of these artifacts remains the M0 governance gate.

## Phase 1 — Data foundation

Implemented:

- Frozen Pydantic interaction, model, tokenizer, generation, and token schemas.
- SQLite migrations with normalized model, tokenizer, interaction, message,
  generation, measurement, and workflow-event tables.
- Append-only database triggers for observed interaction data.
- Content-addressed artifact storage with checksum verification.
- Canonical JSON hashing and record round trips.
- Request idempotency and collision protection.

PostgreSQL migration and production retention policy are intentionally deferred
until local concurrency and data-volume requirements justify them.

## Phase 2 — Token measurement

Implemented:

- Local tokenizer protocol and registry.
- Exact UTF-8 byte tokenizer/chat template for the reference model.
- Separate user, system, history, serialized-input, output, total, special,
  character, and byte counts.
- Context-window rejection and explicit truncation metadata.
- Tokenizer/chat-template identities and hashes.
- Offline-only Hugging Face tokenizer adapter using local assets.
- Unicode, emoji, multilingual, multi-turn, limit, and identity tests.

The reference model meets M1 because it consumes the exact IDs recorded by the
token counter. Each future real model requires its own golden fixtures before
it can independently pass M1.

## Phase 3 — Baseline generation

Implemented:

- Generator protocol and registry.
- Deterministic echo reference generator for end-to-end testing.
- Optional offline Hugging Face generator for manually provisioned assets.
- Local interaction, JSONL batch, token inspection, model listing, record
  display, doctor, and baseline-report CLI commands.
- Transactional persistence, deterministic idempotent replay, and operational
  baseline summaries.

Blocked by missing local assets, not code:

- No production target checkpoint has been selected or benchmarked because the
  workspace contains no model weights and PyTorch/Transformers are not
  installed.
- Correctness and hallucination baselines begin in phase 4 after evidence and
  calibrated evaluation components exist.

The echo model is an engineering reference only and must never be represented
as a quality baseline or production model.
