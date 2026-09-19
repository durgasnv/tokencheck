# Phased delivery roadmap

This roadmap turns the research plan into gated phases. A phase is complete
only when its deliverables and exit criteria have been reviewed. Later phases
may be prototyped for research, but their outputs must not be treated as trusted
inputs until all preceding gates pass.

All work remains local: no hosted model APIs, HTTP application APIs, automatic
runtime downloads, or remote telemetry are permitted.

## Phase map

| Phase | Goal | Primary deliverables | Exit gate |
|---|---|---|---|
| 0. Specification | Make the problem measurable | Taxonomy, rubric, constraints, success metrics | M0: specification approved |
| 1. Data foundation | Make records reproducible | Schemas, storage, dataset policy, versioning | Schema and dataset fixtures pass |
| 2. Token measurement | Establish exact model-aware counts | Tokenizer registry, chat-template hashes, golden tests | M1: counts match model inputs |
| 3. Baseline generation | Establish the untreated model baseline | Local generator, interaction ledger, baseline report | Reproducible baseline accepted |
| 4. Detection and feedback | Build and test evaluation components | Claims, retrieval, NLI, judges, calibration | M2: evaluator reliability passes |
| 5. Dataset construction | Produce trustworthy train/eval releases | Imported data, synthetic data, deduped splits, data cards | M3: dataset review passes |
| 6. Post-training | Test whether validated feedback improves the model | SFT and DPO datasets, adapters, ablations | M4: candidate improves safely |
| 7. Local deployment | Activate candidates safely | CLI workflows, replay, canary, rollback, monitoring | M5: deployment checks pass |
| 8. Continuous learning | Repeat improvement without feedback collapse | Batch selection, audits, retraining and promotion policy | M6: repeated approved cycles |

## Phase 0 — Specification and research framing

Plan coverage: sections 1–3.

Work:

- Approve the hallucination taxonomy and separate groundedness, world
  factuality, correctness, and general response quality.
- Fix the no-API boundary and supported local execution modes.
- Define protected evaluation slices and measurable success/regression limits.
- Select an MVP target-model size range based on local hardware.

Deliverables:

- Labeling guide and examples.
- Evaluation rubric.
- Architecture decision records.
- MVP definition and acceptance scorecard.

Exit criteria:

- Reviewers can label a pilot set consistently.
- Required metrics, risks, and deferred scope are explicit.
- Model licensing and hardware constraints are recorded.

## Phase 1 — Data foundation and provenance

Plan coverage: sections 4–6, 19, and 21.

Work:

- Implement typed interaction, claim, evidence, evaluation, and training
  records.
- Add database migrations and content-addressed local artifact storage.
- Define dataset licenses, provenance, deduplication, contamination checks, and
  source-grouped splitting.
- Version code, data manifests, model files, tokenizers, prompts, and rubrics.

Deliverables:

- Pydantic and JSON schemas.
- SQLite/PostgreSQL schema and migrations.
- JSONL/Parquet fixtures and round-trip tests.
- Dataset and artifact manifests.

Exit criteria:

- Fixtures cover successful, failed, abstained, and disputed evaluations.
- A dataset rebuild produces the same manifest and hashes.
- Backup/restore and artifact-integrity tests pass.

## Phase 2 — Exact token measurement

Plan coverage: section 11.

Work:

- Build a tokenizer registry keyed by exact model and tokenizer revisions.
- Render the actual chat template and count the unpadded model input.
- Store component, serialized-input, output, special-token, character, and byte
  counts.
- Record truncation, throughput, and optional local log probabilities.

Deliverables:

- Model-aware token counter.
- Golden fixtures for every supported model.
- Token inspection CLI and discrepancy report.

Exit criteria:

- Counts match actual local inference tensor lengths.
- Unicode, multilingual, emoji, multi-turn, local-tool, and truncation tests
  pass.
- Tokenizer and chat-template changes cannot occur silently.

## Phase 3 — Baseline generation and interaction ledger

Plan coverage: sections 7, 8, 12, 17, and 18.

Work:

- Benchmark candidate local model sizes and select a target.
- Implement typed generator/tokenizer interfaces and local CLI orchestration.
- Store every generation, configuration, timing, token measurement, and failure
  immutably.
- Establish unmodified-model and cheap deterministic evaluator baselines.

Deliverables:

- Local generation CLI.
- Immutable interaction ledger.
- Target model manifest.
- Baseline performance and resource report.

Exit criteria:

- Stored interactions replay reproducibly within documented nondeterminism.
- Baseline metrics are available by task, domain, language, and length.
- Interrupted and repeated jobs are safe and idempotent.

## Phase 4 — Hallucination detection and automated feedback

Plan coverage: sections 9, 10, 15, and 16.

Work:

- Extract atomic factual claims.
- Retrieve evidence from supplied context and approved local corpora.
- Run NLI, citation, entity, number, and contradiction checks.
- Run independent local evaluator models using structured rubrics.
- Build calibration, consensus, disagreement, and abstention policies.
- Create and adjudicate a stratified human gold set.

Deliverables:

- Claim/evidence graph.
- Detector and evaluator reports.
- Calibrated probabilities and thresholds.
- Gold, silver, analysis-only, quarantine, and rejection policies.

Exit criteria:

- Human inter-annotator reliability is reported.
- Judge-to-human agreement, calibration, order consistency, and slice metrics
  meet approved thresholds.
- Prompt-injection, fake-citation, verbosity, and missing-evidence tests pass.

## Phase 5 — Dataset construction and qualification

Plan coverage: sections 4–6 revisited after evaluator calibration.

Work:

- Import licensed public datasets through an explicit offline setup step.
- Generate diverse responses and typed synthetic errors locally.
- Deduplicate and create source-aware train, validation, and test splits.
- Apply training-admission rules only after calibration.

Deliverables:

- Versioned raw, cleaned, and qualified datasets.
- Data cards, licenses, source proportions, and known limitations.
- Frozen calibration and sequestered test sets.

Exit criteria:

- M3 provenance, license, contamination, and split-isolation review passes.
- Synthetic artifacts do not dominate detector performance.
- Every admitted record traces to sources, evaluators, and evidence.

## Phase 6 — Post-training experiments

Plan coverage: sections 13 and 14.

Work:

- Run optional domain-adaptive pre-training only if baseline evidence supports
  it.
- Train a reversible LoRA/QLoRA SFT adapter.
- Construct high-confidence, length-controlled preference pairs.
- Train a DPO adapter and run source-tier ablations.
- Keep reward modeling and online RL as separately gated research.

Deliverables:

- SFT and DPO dataset manifests.
- Versioned adapters and model cards.
- Learning curves, ablations, and candidate comparison reports.

Exit criteria:

- M4 quality or factuality improvement is statistically supported.
- Protected slices, calibration, safety, verbosity, and resource use do not
  regress beyond approved limits.
- Rollback artifacts exist.

## Phase 7 — Local deployment and monitoring

Plan coverage: sections 20, 22, and 23.

Work:

- Package reproducible local environments and immutable candidate artifacts.
- Replay captured workloads against candidate and incumbent models.
- Run an explicitly bounded local canary.
- Generate local health, drift, resource, and evaluator-disagreement reports.
- Test atomic activation and rollback.

Deliverables:

- Locked environment/container.
- Local run registry and monitoring reports.
- Activation and rollback manifests.

Exit criteria:

- M5 replay, capacity, integrity, activation, and rollback checks pass.
- Training cannot overwrite the active model path.
- Sensitive prompt text is absent from routine logs.

## Phase 8 — Controlled continuous learning

Plan coverage: section 24.

Work:

- Accumulate immutable interaction batches.
- Sample uncertain, disputed, novel, and high-risk records for audit.
- Recalibrate evaluators before admitting new silver data.
- Freeze, train, evaluate, replay, and explicitly approve each candidate.
- Maintain human anchors and previous-model replay sets.

Deliverables:

- Auditable learning-cycle manifests.
- Selection and contribution-cap policies.
- Stop, rollback, and evaluator-drift procedures.

Exit criteria:

- M6 requires multiple successful manually approved cycles.
- The process detects evaluator and target drift independently.
- No live interaction can trigger immediate training or activation.

## Dependency rules

- Token analysis depends on pinned model and tokenizer revisions.
- Automated labels cannot enter training until human calibration passes.
- Dataset qualification depends on fixed split and contamination policies.
- Post-training depends on immutable dataset manifests.
- Deployment depends on protected-slice evaluation and rollback artifacts.
- Continuous learning depends on repeated successful manual promotion cycles.

## Commit sequence

Each phase should use focused, single-line conventional commits. Before every
commit, the exact changes and rationale must be explained. No commit is pushed
unless explicitly requested.
