# Part 5 — Platform and operations

## 17. Model architecture

**Work:** Define typed local interfaces for generation, tokenization, claims,
retrieval, hallucination detection, evaluation, calibration, consensus, dataset
building, training, and model registration.

**Why:** Replaceable contracts enable controlled comparisons without coupling
the system to one model or runtime.

**Data:** Representative successful, failed, abstained, and versioned inputs
and outputs for every component.

**Output:** Python protocols/classes and conformance tests.

**Tools:** Protocols or abstract base classes, Pydantic/dataclasses, dependency
injection, and explicit factories.

**Risks:** Engine-specific object leakage, global mutable model state, and
inconsistent probability meanings.

**Validation:** Fake implementations, contract tests, deterministic replay, and
component-swap integration tests.

## 18. Local application and orchestration architecture

This replaces a backend/API design because APIs are prohibited.

**Work:** Provide local commands for interaction, batch generation, evaluation,
token inspection, dataset building, SFT/DPO training, and reports. Use an
in-process orchestrator and a durable local database job table. Communicate by
function calls, database rows, and local files.

**Why:** CLI orchestration remains reproducible and automatable without network
services or an HTTP application API.

**Data:** Local configuration, model/artifact paths, database location, command
arguments, and job state.

**Output:** Versioned CLI, structured logs, stable exit codes, and resumable
jobs.

**Tools:** Typer, Pydantic Settings, SQLAlchemy, Alembic, Rich, and
SQLite/PostgreSQL. Avoid network queues initially.

**Risks:** Concurrent GPU jobs, interruption, duplicate retry, artifact damage,
and configuration drift.

**Validation:** CLI/help snapshots, exit codes, interruption/resume,
idempotency, transactions, and temporary-directory integration tests.

## 19. Database and storage design

**Work:** Implement the normalized entities in [data-schema.md](../data-schema.md)
and content-addressed local artifact storage. Preserve raw records append-only;
supersede rather than overwrite derived results.

**Why:** Structured queries serve analysis and selection while large immutable
payloads and checkpoints belong in artifact files.

**Data:** Volume estimates, artifact sizes, retention, sensitive-data policy,
and backup capacity.

**Output:** Migrations, artifact layout, backup/restore procedure, retention,
and access rules.

**Tools:** SQLite for a single-process prototype, PostgreSQL for concurrent
local work, local filesystem artifacts, and encrypted volumes where needed.

**Risks:** PII retention, database/file inconsistency, orphans, exposure, and
migration failure.

**Validation:** Constraints, atomic writes, checksum/orphan audits,
backup/restore drills, and access tests.

## 20. Experiment tracking

**Work:** Track code, configuration, models/tokenizers, datasets,
prompts/rubrics, seeds, environment, hardware, metrics, and artifacts.

**Why:** Comparisons are invalid when an implicit dependency changes.

**Data:** Every evaluation/training input and environment/hardware metadata.

**Output:** Local experiment records and reproducible run manifests.

**Tools:** Local MLflow Python integration and filesystem/database storage. A
remote tracking server is not required or allowed.

**Risks:** Duplicate artifacts, omitted defaults, and mutable paths.

**Validation:** Reproduce an evaluation from its manifest and verified local
artifacts alone.

## 21. Model and dataset versioning

**Work:** Use Git for code/configuration and immutable content hashes or DVC
with a local remote for large artifacts. Model identity includes weights,
adapter, tokenizer, template, quantization, runtime, and generation settings.

**Why:** A display name cannot reproduce output or tokenization.

**Data:** Hashes, licenses, transformations, split policy, metrics, and
evaluator versions.

**Output:** Data cards, model cards, manifests, and local registry index.

**Tools:** Git, explicitly configured Git LFS if needed, DVC local storage,
safetensors, SHA-256, and optional local MLflow metadata.

**Risks:** Mutable aliases, incomplete tokenizer artifacts, lost source data,
and unversioned dependencies.

**Validation:** Deterministic manifests, checksum verification, and rejection
of mutable identifiers in evaluation/deployment configuration.

## 22. Monitoring

**Work:** Record local latency, failures, tokens, throughput, resource usage,
truncation, hallucination, abstention, evaluator disagreement, data drift,
version mismatches, and disk/database growth.

**Why:** Quality and operational regressions can appear after any model or data
change.

**Data:** Workflow events, timings, resource samples, versions, and aggregates.

**Output:** Local metrics tables, generated reports, and CLI warnings.

**Tools:** Structured Python logging, psutil, local NVIDIA bindings when
available, and local report generation. No remote telemetry collectors.

**Risks:** Sensitive text in logs, high-cardinality data, overhead, and unstable
thresholds.

**Validation:** Inject failures and mismatches, reconcile database totals, and
verify routine logs exclude sensitive raw text.

## 23. Deployment

**Work:** Package local development, evaluation, shadow, canary, and active
profiles. Shadow/canary mean replaying bounded local workloads, not routing web
traffic. Register, evaluate, review, replay, canary, compare, then explicitly
activate or reject each candidate.

**Why:** Activation must be reversible and independent from training.

**Data:** Checksummed artifacts, environment lock, evaluation report, approval,
and rollback pointer.

**Output:** Local package/container, activation manifest, and rollback process.

**Tools:** Docker/Podman if available, uv lockfiles or Conda, safetensors, local
configuration, and atomic filesystem/manifest switching.

**Risks:** Environment drift, resource shortage, corruption, and training that
overwrites the active model.

**Validation:** Fresh-environment installation, startup, workload replay,
capacity, checksum, activation, and rollback tests. Training never writes to
the active path.
