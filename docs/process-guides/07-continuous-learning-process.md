# Controlled continuous-learning process

## Purpose

Continuous learning organizes repeated improvement cycles without allowing a
live interaction, automated judge, or training script to promote itself.
TokenCheck implements a control-plane state machine; it does not automatically
run training or deployment.

## Audit selection

Candidate records receive priority from risk, evaluator disagreement,
uncertainty, novelty, and proximity to the hallucination decision boundary.
Selection enforces:

- A minimum age before use, preventing immediate self-training.
- A maximum number from one source.
- A maximum number from one generator.
- An explicit total selection limit.

The selected records go to human audit or additional evidence collection.

## Evaluator drift

An evaluator calibration snapshot records evaluator identity/version, sample
count, Brier score, expected calibration error, and human agreement. The cycle
cannot declare evaluators validated while configured drift violations remain.

Changing evaluator identity is reported separately because agreement from the
old evaluator cannot automatically validate a new one.

## Required state sequence

```text
created
  -> batch_selected
  -> audited
  -> evaluators_validated
  -> dataset_frozen
  -> trained
  -> evaluated
  -> replayed
  -> approved
  -> activated
  -> rolled_back (when required)
```

Any active non-terminal stage may move to `stopped` with a recorded reason.
`stopped` and `rolled_back` are terminal. A cycle cannot skip stages.

## Evidence required at gates

- Batch selection: selection manifest and record count.
- Audit: human annotation count and completed adjudication.
- Evaluator validation: calibration snapshot and zero unresolved drift issues.
- Dataset freeze: immutable dataset manifest hash.
- Training: training-run hash and candidate ID.
- Evaluation: report hash and approved promotion decision.
- Replay: replay report and passing protected slices.
- Approval: named approver and approval-record hash.
- Activation: deployment activation ID.
- Rollback: rollback activation ID and approver.

These fields prove that prerequisite work was recorded. Operators must still
check that each referenced artifact is genuine and approved.

## Commands

```bash
PYTHONPATH=src python -m tokencheck audit select \
  --input audit-candidates.jsonl --output selected-audit.jsonl \
  --limit 100 --minimum-age-hours 24

PYTHONPATH=src python -m tokencheck cycle create cycle-001 \
  --actor operator --reason "approved research batch"

PYTHONPATH=src python -m tokencheck cycle advance cycle-001 \
  --stage batch_selected --actor operator \
  --reason "selection reviewed" --evidence selection-evidence.json

PYTHONPATH=src python -m tokencheck cycle status cycle-001
```

## Feedback-loop protections

- Keep immutable human-anchor and previous-model replay sets.
- Recalibrate evaluators before admitting new silver data.
- Cap contribution by source and generator.
- Preserve gold, silver, analysis, quarantine, and rejected tiers.
- Never change a frozen dataset under the same manifest hash.
- Require protected-slice evaluation before approval.
- Keep target-model drift separate from evaluator drift.
- Require multiple successful manual cycles before declaring M6 complete.

## Common failures

- Training on a model response immediately after generation.
- Letting a new evaluator approve data using an old evaluator's calibration.
- Considering a recorded stage transition proof that external work succeeded.
- Activating a candidate because training completed rather than because all
  evaluation, replay, and approval gates passed.
