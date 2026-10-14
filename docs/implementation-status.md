# Implementation status

## Phase 0 — Specification

Implemented:

- Hallucination labeling guide.
- Multidimensional response rubric.
- Phase 0–3 success criteria.
- Local-only/no-API and append-only-ledger architecture decisions.
- Local CPU, memory, disk, and supported-accelerator inspection.
- Dated local hardware baseline with explicit WSL and capacity limitations.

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
- Append-only tokenization and generation failure records with idempotent
  failed-request replay.

PostgreSQL migration and production retention policy are intentionally deferred
until local concurrency and data-volume requirements justify them.

## Phase 2 — Token measurement

Implemented:

- Local tokenizer protocol and registry.
- Exact UTF-8 byte tokenizer/chat template for the reference model.
- Separate user, system, history, serialized-input, output, total, special,
  character, and byte counts.
- Explicit local-tool context-token counts and generation output-token
  throughput.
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
- Target-model candidate manifests with license and capacity provenance.
- Streaming model-asset checksums, essential-asset validation, remote-code and
  symlink rejection, and hardware compatibility reports.
- Qualification-gated local prompt-suite benchmarks with persisted
  interactions, slice metadata, token counts, latency percentiles, throughput,
  process peak RSS, failure continuation, and response hashes.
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
- Model-load duration, GPU VRAM, and isolated model-memory measurements still
  require a separate local capacity observation; the benchmark times generation
  and reports the process-wide RSS high-water mark.

The echo model is an engineering reference only and must never be represented
as a quality baseline or production model.

## Phase 4 — Hallucination detection and automated feedback

Implemented:

- Sentence-level atomic-claim baseline.
- Explicit local evidence records and lexical retrieval.
- Deterministic support, contradiction, insufficient-evidence, and
  non-factual claim labels.
- Structured evaluator results, confidence, calibration metrics, consensus,
  disagreement quarantine, and training eligibility policy.
- Equal-weight evaluator-family consensus with within-family and cross-family
  disagreement; silver eligibility requires at least two distinct families.
- Content-addressed snapshots bind every new evaluation to the exact ordered
  evidence documents it examined.
- Append-only evaluation records and a local `tokencheck evaluate` command.

The lexical detector is a transparent baseline, not a replacement for a
calibrated NLI or independent local evaluator model. Human gold-set collection,
independent evaluator models, and threshold approval remain Phase 4 gates.

## Phase 5 — Dataset qualification

Implemented:

- Offline JSONL import requiring source, version, license, group, and task.
- Exact-content deduplication, contribution caps, and source-group isolation.
- Checksummed train/validation/test exports, manifests, and data cards.
- Explicit synthetic quantity/negation corruptions linked to their parent.
- Local `tokencheck dataset build` and `tokencheck dataset synthesize` commands.

Public datasets must still be manually provisioned and license-reviewed before
being supplied to these commands.

## Phase 6 — Post-training preparation and candidate gates

Implemented:

- SFT exports from gold/silver records only.
- DPO pairs only from qualified parent records and transparent synthetic rejects.
- Checksummed training manifests and max-completion safety filtering.
- Frozen-release verification covering manifest hashes, artifact checksums,
  record counts, split placement, unique IDs, sources, and eligibility counts.
- Gold and silver qualification provenance bound to approved M2 evidence.
- Training admission requiring approved M2 and M3 gates, with the exact dataset
  manifest included in M3 evidence.
- Local training dry-run validation covering dependency availability, manifest
  and artifact integrity, record structure, and protected model paths.
- Explicit offline SFT and DPO execution using local Transformers, PEFT, and TRL
  assets, atomic output staging, metric capture, and artifact hashing.
- Conversational prompt/completion SFT exports with explicit completion-only
  loss, preventing prompt tokens from becoming training targets.
- Candidate promotion policy that rejects protected-metric regressions.
- Local `tokencheck training export`, `training dry-run`, and `training run`
  commands.

Actual LoRA or full-parameter SFT/DPO execution remains gated on manually
provisioned local weights, the optional training dependencies, approved data,
and an explicit operator command. QLoRA is not yet implemented. No training is
started automatically.

## Phase 7 — Local deployment and monitoring

Implemented:

- Content-addressed local experiment manifests.
- Candidate manifests covering model identity, artifacts, run, evaluation,
  promotion decision, and environment hashes.
- Artifact checksum verification before canary, activation, or rollback.
- Atomic active-model pointer replacement and append-only activation events.
- Explicit approver and reason requirements.
- Bounded local workload replay.
- Privacy-safe aggregate monitoring and drift alerts.
- Local `deployment` and `monitor` CLI commands.

A real M5 pass still requires a provisioned candidate model, representative
workload replay, capacity measurements, and an operator-approved rollback drill.

## Phase 8 — Controlled continuous learning

Implemented:

- Delayed audit selection prioritized by risk, uncertainty, disagreement, and
  novelty, with source and generator caps.
- Separate evaluator-calibration drift checks.
- Append-only learning-cycle events and atomic current state.
- Strict stage ordering from collection through audit, calibration, frozen
  dataset, training, evaluation, replay, approval, and activation.
- Mandatory evidence fields and human approval records for transitions.
- Terminal stop and rollback states.
- Local `audit select` and `cycle` CLI commands.

The system coordinates approved artifacts but never launches a training run or
activates its result automatically. M6 remains a governance gate requiring
multiple successful human-approved cycles.

## Milestone validation tooling

Implemented after Phases 0–8:

- Immutable milestone evidence packages with SHA-256 artifact hashes.
- Role-specific approvals tied to the current evidence ID.
- Protection against stale evidence and duplicate role approval.
- Gate reports distinguishing pending, ready-for-approval, and approved states.
- Reviewer-attributed golden token fixtures and consumed-token verification.
- Append-only independent human claim annotations and adjudications.
- Inter-annotator agreement, Brier score, expected calibration error, and
  configurable M2 calibration gates.
- Local `milestone`, `tokens capture-fixture`, `tokens verify-fixtures`, and
  `annotation` commands, plus local hardware inspection and model qualification.

Current external prerequisites remain unchanged: a project owner must approve
M0, real local model assets are required to run qualification and produce the
production M1 report, and a human-annotated gold set plus independent local
evaluators are required for M2.
The tooling records evidence but cannot legitimately create those approvals or
human judgments itself.
