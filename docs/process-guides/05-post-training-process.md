# Post-training preparation process

## Purpose

This process creates validated SFT and DPO files, checks whether a local
training job is launchable, executes an explicitly enabled local job, and
determines whether a trained candidate is safe to promote. TokenCheck never
starts training from a live interaction or automatic learning-cycle transition.

## SFT export

Supervised fine-tuning teaches the model to produce a desired response for a
prompt. TokenCheck exports only non-synthetic records marked `gold_eligible` or
`silver_eligible`.

The eligibility string alone is not trusted. Gold records must contain the
SHA-256 hash of a human-adjudication artifact and silver records must contain
the SHA-256 hash of a calibrated evaluator-consensus artifact. Those hashes
must be part of the currently approved M2 evidence package.

Each SFT export stores the user conversation in `prompt` and the approved
assistant answer in `completion`, plus provenance, evaluation ID,
qualification, source, version, and eligibility tier. The trainer uses
completion-only loss: prediction errors are scored on the assistant completion,
not on the user prompt. Analysis-only, quarantined, rejected, and over-limit
completions are excluded.

The exporter does not accept a second records file. It reads the train,
validation, and test files named by the dataset manifest and verifies their
checksums, counts, split placement, identifiers, sources, and eligibility
totals. M3 must be approved and its evidence must contain that exact manifest.

## DPO export

Direct Preference Optimization needs:

```text
prompt + chosen response + rejected response
```

The current builder pairs a qualified natural parent response with explicitly
marked synthetic corruptions. This is suitable for pipeline testing, not proof
that the preference distribution represents real model failures. Human or
well-calibrated preference pairs should be added before production training.

## Training dry run

The dry run checks:

- The local model directory exists.
- Output is outside the base and active model directory trees.
- The training manifest and selected SFT/DPO artifact have valid hashes and row
  counts.
- The selected artifact contains at least one structurally valid record.
- PyTorch, Transformers, Datasets, Accelerate, PEFT, and TRL are installed
  locally.
- Network access is not required.

It does not load weights or change a model. Actual training remains an explicit
operator action outside the automatic learning-cycle state machine.

## Commands

```bash
PYTHONPATH=src python -m tokencheck training export \
  --dataset-manifest datasets/release-v1/manifest.json \
  --milestone-registry var/milestones \
  --output datasets/training-v1 \
  --name local-training --version 1

PYTHONPATH=src python -m tokencheck training dry-run \
  --config local-training-config.json \
  --active-model-dir models/active

PYTHONPATH=src python -m tokencheck training run \
  --config local-training-config.json \
  --active-model-dir models/active
```

Use `dry_run: true` for the dry run. Review its report, change the configuration
to `dry_run: false`, and invoke `training run` deliberately. The runner forces
offline library modes, disables external reporting, loads the checkpoint with
remote code disabled, stages files in a temporary directory, and publishes the
candidate output only after training succeeds. See
[Local training execution](10-local-training-execution.md) for the full
configuration and output format.

Before running the export, use the milestone commands described in
`09-milestone-validation.md` to approve M2 and M3. Include each qualification
artifact in M2 evidence and `datasets/release-v1/manifest.json` in M3 evidence.
The generated training manifest records both evidence IDs so reviewers can
reconstruct the admission decision.

## Candidate evaluation and promotion

Compare the candidate and incumbent on the identical frozen suite. A metric has
a direction: accuracy is higher-is-better, while hallucination rate and latency
are lower-is-better. The promotion policy requires the primary metric to meet
its improvement threshold and rejects any protected metric regression beyond
its allowance.

Recommended protected dimensions include critical hallucination rate, safety,
human-anchor performance, calibration, refusals, output tokens, latency, and
memory.

## Validation

- Re-tokenize training examples with the base model tokenizer.
- Confirm assistant-only loss masks when using conversational SFT.
- Balance sources, tasks, lengths, languages, and eligibility tiers.
- Compare equal-data and equal-compute baselines.
- Run multiple seeds when affordable.
- Test general capabilities and memorization.
- Retain the base model and every adapter for rollback.

## Common failures

- Training directly on a judge's unvalidated correction.
- Marking a record gold or silver without an approved qualification artifact.
- Supplying records that differ from the frozen dataset release.
- Learning verbosity because longer answers receive higher scores.
- Treating synthetic rejected answers as naturally representative.
- Writing training output into the active model directory.
- Promoting on an aggregate score despite a protected regression.
