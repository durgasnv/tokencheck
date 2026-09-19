# Part 4 — Feedback pipeline, training, and evaluator validation

## 12. Automated feedback pipeline

**Work:** Validate/redact input; pin the target version; serialize and tokenize;
generate locally; extract claims; retrieve evidence; run deterministic, NLI,
and local evaluator checks; calibrate and aggregate; assign eligibility; store
all artifacts; and queue uncertain cases for audit.

**Why:** A fixed transaction makes evaluation reproducible and prevents failed
or partial records from entering training.

**Data:** Interaction inputs, model manifests, evidence, outputs, evaluator
results, task policy, and workflow events.

**Output:** A complete interaction or explicit partial/failed state with retry
history.

**Tools:** In-process Python components, local SQLite/PostgreSQL job records,
Typer CLI, and structured logs.

**Risks:** Prompt injection, retry duplication, partial writes,
nondeterminism, GPU contention, and cascading failures.

**Validation:** Idempotency, typed outputs, deterministic replay, retry and
timeout behavior, transactions, and injected failures.

## 13. Training strategy

**Work:** Separate foundation pre-training from scratch, optional continued
domain pre-training, SFT, preference optimization, and reward-model research.
Foundation training is deferred. Domain adaptation runs only when baseline
evidence shows a need. SFT uses verified demonstrations/corrections; preference
training uses validated pairs.

**Why:** These stages require different data and compute and solve different
problems. Keeping them separate enables causal attribution.

**Data:** Licensed unlabeled corpora, gold/silver demonstrations, preference
pairs, frozen tests, and previous-model replay records.

**Output:** Independently versioned checkpoints/adapters and manifests.

**Tools:** Transformers, PEFT, TRL, Accelerate, locally supported quantization,
and local MLflow. Train only on assistant/completion tokens when masks are
correct.

**Risks:** Catastrophic forgetting, label noise, leakage, style overfitting,
memorization, and reward hacking.

**Validation:** Learning curves, multiple seeds where affordable, equal-data
baselines, untouched tests, memorization probes, and general-capability suites.

## 14. Post-training strategy

**Work:** Start with reversible LoRA/QLoRA SFT, then DPO on pairs with clear
margins and reliable consensus. Include uncertainty and missing-context
responses. Keep reward models separately gated and defer online RL.

**Why:** Adapters are cheaper, reversible, and easier to compare than replacing
base weights.

**Data:** Verified ideal responses, length-controlled chosen/rejected pairs,
balanced tasks/domains, and protected replay examples.

**Output:** Adapters, dataset manifests, training reports, and model cards.

**Tools:** PEFT and TRL SFT/DPO with local models and datasets.

**Risks:** Length bias, preference ties, synthetic overrepresentation,
excessive refusal, and capability loss.

**Validation:** Blinded base/adapter comparisons, source-tier ablations, human
preferences, calibration checks, and rollback artifacts.

## 15. Evaluation methodology

**Work:** Maintain a frozen vector scorecard:

- Generation: correctness, relevance, completeness, instruction following,
  style, safety, and appropriate uncertainty.
- Hallucination: claim precision/recall/macro F1, span F1, PR-AUC,
  hallucinations per claim, severe-error rate, and evidence attribution.
- Evaluators: weighted kappa or Krippendorff's alpha, Spearman correlation,
  MAE, pairwise/order agreement, calibration, and abstention coverage.
- Operations: latency, throughput, memory, failure, and truncation.

**Why:** A composite score can conceal unacceptable regressions.

**Data:** Frozen gold records, slice metadata, repeated runs, telemetry, and
candidate comparisons.

**Output:** Machine-readable metrics and human-readable reports with examples
and confidence intervals.

**Tools:** scikit-learn, SciPy, statsmodels, Pandas/Polars,
matplotlib/seaborn, and local MLflow.

**Risks:** Multiple comparisons, benchmark overfitting, easy-class dominance,
and evaluator leakage.

**Validation:** Freeze metric code, bootstrap intervals, report per-class and
per-slice results, and preserve a sequestered test set.

## 16. Validation of model-generated feedback

**Work:** Create a stratified gold set with two blinded independent annotators
and adjudication. Compare single/ensemble, same/cross-family,
reference-free/reference-based, direct/pairwise, order-swapped, and repeated
evaluator configurations. Calibrate confidence empirically.

**Why:** This determines whether automated feedback can safely become training
data and which cases require human review.

**Data:** Gold annotations, evidence, raw judge results, rubric versions,
identities, order swaps, and repeats.

**Output:** Reliability matrices, calibration models, admission thresholds, and
an evaluator error taxonomy.

**Tools:** Fully local annotation workflow, scikit-learn calibration,
statistical notebooks, and stored adjudication records.

**Risks:** Human disagreement, evaluator correlation, bad evidence,
miscalibration, and audit-selection bias.

**Validation:** Report pre-adjudication human agreement, post-adjudication
judge agreement, order consistency, calibration, and selective accuracy.
Revalidate after every evaluator, prompt, or rubric change.

### Training admission tiers

- `gold_eligible`: human-adjudicated and evidence-backed.
- `silver_eligible`: calibrated reference-backed consensus above threshold.
- `analysis_only`: weak or single-evaluator signal.
- `quarantined`: disagreement, missing evidence, injection, or novelty.
- `rejected`: corrupted, duplicated, contaminated, or policy-invalid.

Delay training batches, cap contribution by source/generator, keep immutable
human anchors, and measure evaluator drift separately from target drift.
