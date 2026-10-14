# Local deployment and monitoring process

## Purpose

This process verifies a candidate, records limited replay or canary activity,
activates it only after explicit approval, monitors aggregate behavior, and
supports a verified rollback.

## Candidate registration

A candidate manifest contains:

- Candidate and model identity.
- Paths, byte sizes, and SHA-256 checksums for all model artifacts.
- Training-run manifest hash.
- Evaluation-report hash.
- Promotion-decision hash.
- Environment hash.

Registration does not activate the model. Candidate IDs are path-safe and
cannot contain directory traversal sequences.

## Verification and activation

Before canary or active status, TokenCheck rereads every artifact and compares
its size and checksum with the registered manifest. Any change blocks
activation.

Activation requires an operator name and reason. The event is written to an
append-only file, then the active pointer is replaced atomically. **Atomic**
means other processes see either the old complete pointer or the new complete
pointer, never a partially written file.

A canary event does not replace the active pointer. It records permission for a
bounded local candidate trial.

## Shadow replay

Replay runs a fixed number of captured local workloads against a generator and
records aggregate latency and token measurements. The function rejects a
workload larger than its explicit limit. A real deployment comparison should
run both incumbent and candidate against the same ordered inputs and evaluation
suite.

## Monitoring

The local monitoring report contains counts and averages for interactions,
evaluations, failures, truncations, latency, tokens, hallucination probability,
evaluator disagreement, and abstention. It intentionally excludes prompt and
response text.

`interactions` counts completed generations. `failures` is read independently
from the append-only failed-attempt ledger, so tokenizer or model failures are
visible without fabricating latency, token, or response values. To calculate a
total attempt count, add `interactions` and `failures`.

Drift comparison measures relative changes between a frozen baseline report and
a current report. Alerts are investigation signals, not automatic proof that a
model is bad.

## Commands

```bash
PYTHONPATH=src python -m tokencheck deployment register --help
PYTHONPATH=src python -m tokencheck deployment verify <candidate-id>
PYTHONPATH=src python -m tokencheck deployment activate <candidate-id> \
  --approved-by reviewer --reason "all release gates passed"
PYTHONPATH=src python -m tokencheck deployment status
PYTHONPATH=src python -m tokencheck monitor
PYTHONPATH=src python -m tokencheck deployment rollback \
  --approved-by reviewer --reason "protected metric regression"
```

## Validation

- Run checksum-corruption tests.
- Replay representative and protected workloads.
- Measure capacity, latency, memory, and disk use on the target machine.
- Perform a rollback drill before production use.
- Confirm training output cannot overwrite active artifacts.
- Keep secrets and raw user content out of ordinary logs.

## Common failures

- Treating registration as approval.
- Activating mutable artifact paths without checksum verification.
- Running a canary with no explicit size or duration.
- Alerting only on mean quality while missing a protected slice.
- Keeping a rollback pointer whose artifacts were deleted or changed.
