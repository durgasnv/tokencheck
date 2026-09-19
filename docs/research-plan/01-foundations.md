# Part 1 — Problem definition, objectives, and MVP

## 1. Precise problem definition

**Work:** Build an evidence-aware local platform that records model
interactions, measures exact token use, produces structured feedback, detects
unsupported claims, and creates validated post-training datasets. Define
claim-level labels as `supported`, `contradicted`,
`not_enough_information`, and `non_factual`; reserve `mixed` for aggregation.

**Why:** A hallucination boolean conflates false claims, missing evidence,
incorrect reasoning, irrelevance, and creative content. Groundedness, world
factuality, task correctness, and general quality require separate measures.

**Data:** Full conversations, serialized inputs, context, references,
responses, claims, evidence spans, model settings, token measurements,
evaluator outputs, and human audit labels.

**Output:** Task taxonomy, annotation guide, evaluation rubric, examples, and a
list of deferred problems.

**Tools:** Markdown decision records, Pydantic/JSON Schema contracts, and a
small manually reviewed pilot set.

**Risks:** Ambiguous claims, changing facts, reviewer disagreement, and treating
missing evidence as contradiction.

**Validation:** Two reviewers independently label the pilot, a third adjudicates
disagreements, and the guide is revised before detector development.

## 2. System objectives

**Work:** Fix measurable objectives for reproducibility, evaluator reliability,
model improvement, factuality, safety, latency, memory, and storage.

**Why:** A better aggregate judge score can conceal regressions in factuality,
verbosity, calibration, or general capability.

**Data:** Representative tasks, local hardware, supported languages and
domains, latency expectations, and risk limits.

**Output:** An acceptance scorecard covering deterministic tokenization,
human/evaluator agreement, hallucination metrics, quality slices, resource
budgets, and maximum protected-slice regressions.

**Tools:** Pytest, local benchmark runners, Pandas/Polars, SciPy,
scikit-learn, and local MLflow.

**Risks:** Optimizing one benchmark or setting arbitrary thresholds before a
baseline exists.

**Validation:** Freeze metric definitions and test manifests before training;
use confidence intervals for comparisons.

## 3. Minimum viable version

**Work:** Build one small local target, its exact tokenizer, an independent
local evaluator, claim extraction, evidence-based NLI, local storage, CLI
workflows, a human calibration set, dataset exporters, and one LoRA/QLoRA
experiment.

**Why:** This is the smallest system that tests the complete hypothesis without
premature distributed infrastructure or autonomous retraining.

**Data:** Engineering prompts plus at least 300–500 stratified human-reviewed
interactions for initial calibration.

**Output:** A reproducible local pipeline and baseline research report.

**Tools:** Python, Typer, Transformers, PyTorch, vLLM or llama.cpp where
compatible, sentence-transformers, local NLI, SQLAlchemy/Alembic, and local
MLflow.

**Risks:** Insufficient GPU capacity, correlated generator/evaluator bias,
licensing constraints, and a narrow prompt distribution.

**Validation:** Cover factual QA, grounded QA, summarization, instruction
following, unanswerable prompts, long context, and adversarial cases. No
evaluator-only labels enter training before reliability is measured.
