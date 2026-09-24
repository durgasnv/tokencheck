# Local operator runbook

This runbook gives a safe order for using the implemented system. Replace
example paths and identifiers with immutable local values.

## 1. Check the environment

```bash
PYTHONPATH=src python -m tokencheck doctor
pytest
```

Confirm `network_required` is false. The doctor reports whether optional local
model dependencies are installed.

## 2. Initialize and generate

```bash
PYTHONPATH=src python -m tokencheck init --root var
PYTHONPATH=src python -m tokencheck interact \
  --root var --prompt "Example question" --request-id request-001
```

Save the returned interaction ID. The same request ID and same inputs are safe
to retry. Different inputs with that request ID are rejected.

## 3. Inspect tokenization

```bash
PYTHONPATH=src python -m tokencheck tokens inspect \
  --prompt "Example question"
```

For a real model, verify the model/tokenizer revision and chat-template hash
match the checkpoint used by generation.

## 4. Evaluate with local evidence

Create evidence JSONL using the schema described in the evaluation guide, then:

```bash
PYTHONPATH=src python -m tokencheck evaluate <interaction-id> \
  --root var --evidence evidence.jsonl
```

Do not treat the lexical baseline as a human-validated factuality decision.

## 5. Build a dataset release

Prepare strict dataset-record JSONL with provenance and eligibility fields.

```bash
PYTHONPATH=src python -m tokencheck dataset build \
  --input records.jsonl --output datasets/release-v1 \
  --name release --version 1
```

Review `manifest.json` and `DATA_CARD.md`. Verify source licenses and split
isolation before approving the release. Approve M2 with the human-adjudication
and calibrated-consensus artifacts used by trusted records. Approve M3 with
the exact `manifest.json` file as evidence.

## 6. Export training data

```bash
PYTHONPATH=src python -m tokencheck training export \
  --dataset-manifest datasets/release-v1/manifest.json \
  --milestone-registry var/milestones \
  --output datasets/training-v1 --name training --version 1
```

The export fails if M2 or M3 is unapproved, the release has changed, or a
trusted record's qualification hash is absent from M2 evidence. Review the
recorded evidence IDs and excluded counts, then inspect SFT/DPO examples. Run a
dry check against a manually provisioned model path. Follow
[Local training execution](10-local-training-execution.md) to create a reviewed
configuration and invoke the explicit local `training run` command.

## 7. Evaluate a trained candidate

Run the frozen suite against incumbent and candidate. Create a promotion
decision covering the primary metric and every protected metric. Perform
bounded replay on the target machine. Record all run, dataset, evaluation,
environment, and decision hashes.

## 8. Register and verify a candidate

```bash
PYTHONPATH=src python -m tokencheck deployment register --help
PYTHONPATH=src python -m tokencheck deployment verify <candidate-id>
```

Do not modify registered artifact files. Any byte change invalidates
verification.

## 9. Canary and activate

Use `--mode canary` for an explicitly bounded trial. Canary does not replace the
active pointer. After reviewing canary results:

```bash
PYTHONPATH=src python -m tokencheck deployment activate <candidate-id> \
  --mode active --approved-by reviewer --reason "all gates passed"
```

## 10. Monitor and roll back

```bash
PYTHONPATH=src python -m tokencheck monitor --root var
PYTHONPATH=src python -m tokencheck deployment status
```

If a protected threshold is breached:

```bash
PYTHONPATH=src python -m tokencheck deployment rollback \
  --approved-by reviewer --reason "describe the breached gate"
```

## 11. Use a continuous-learning cycle

Create a cycle only after defining selection limits and human-review capacity.
Advance exactly one stage at a time with a reviewed JSON evidence file. The
cycle records coordination state; it does not execute the referenced training,
evaluation, or deployment operation.

## Incident checklist

- Stop promotion or the learning cycle.
- Preserve interaction, evaluation, model, dataset, and environment hashes.
- Identify whether the problem is target drift, evaluator drift, bad evidence,
  data contamination, tokenizer mismatch, or operational failure.
- Roll back when an active candidate is implicated.
- Add the failure to a protected regression test before a later promotion.
