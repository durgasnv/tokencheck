# Part 6 — Continuous learning and milestone gates

## 24. Continuous-learning strategy

**Work:** Use controlled batches:

1. Accumulate immutable interactions.
2. Run automated evaluation.
3. Sample uncertain, disputed, novel, and high-risk records.
4. Obtain targeted human adjudication.
5. Recalibrate evaluators.
6. Freeze a candidate dataset.
7. Train candidate adapters.
8. Compare with the incumbent.
9. Replay local shadow and canary workloads.
10. Require explicit activation approval.
11. Retain rollback artifacts and monitor later batches.

**Why:** Immediate self-training can amplify correlated generator and evaluator
errors.

**Data:** Time-stamped interactions, selection reasons, adjudications,
calibration results, dataset manifests, candidate metrics, and activation
history.

**Output:** Auditable learning cycles containing data/model versions,
evaluation reports, decisions, and rollback targets.

**Tools:** Local scheduled CLI jobs, database job state, versioned YAML,
PEFT/TRL, and local MLflow.

**Risks:** Temporal drift, common-prompt overrepresentation, evaluator drift,
catastrophic forgetting, self-style reinforcement, and gradual verbosity or
resource growth.

**Validation:** Keep human-anchor and previous-model replay sets, cap data by
source/generator, revalidate evaluators before each silver release, and stop or
roll back on protected-slice, factuality, calibration, safety, or resource
regression.

## Milestone gates

- **M0 — Specification:** Taxonomy, schema, rubric, constraints, and metrics are
  approved.
- **M1 — Measurement:** Token fixtures match actual local model input lengths.
- **M2 — Evaluation:** Evaluator accuracy, calibration, and abstention pass on
  human gold data.
- **M3 — Dataset:** Provenance, licenses, deduplication, and split isolation pass
  review.
- **M4 — Training:** A candidate improves target metrics without unacceptable
  protected-slice regression.
- **M5 — Deployment:** Local replay, canary, activation, and rollback pass.
- **M6 — Continuous learning:** Multiple manually approved cycles succeed
  without feedback degradation.

## Stop and rollback rules

Stop candidate promotion or roll back an active candidate when any approved
limit is breached for:

- Critical hallucinations or unsupported claims.
- Protected task, language, domain, or safety slices.
- Evaluator calibration or disagreement.
- Excessive refusal, verbosity, or token consumption.
- Latency, throughput, memory, or storage.
- Dataset provenance, contamination, or integrity.

Near-budget or incomplete work must not be labeled successful. A cycle remains
pending until its required validation and approval are complete.

## Relationship to the delivery roadmap

The complete ordering, dependencies, deliverables, and exit criteria are in
[the phased roadmap](../phases.md). Continuous-learning automation is the last
phase and must not be enabled merely because individual training scripts exist.
