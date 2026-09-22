# Milestone validation and approval process

## Why milestones exist

An implemented feature is not proof that the feature is reliable on real data.
TokenCheck separates implementation from validation using milestone gates M0
through M6.

A gate has three states:

- `pending`: no current evidence package exists.
- `ready_for_approval`: evidence exists, but required reviewers have not all
  approved it.
- `approved`: every required role approved the same current evidence ID.

The software never assigns an approval to itself.

## Evidence records

An evidence package contains the milestone, a summary, submitter, local artifact
paths, and SHA-256 checksums. The content-derived evidence ID changes when an
artifact changes. Historical evidence files are immutable.

Submitting new evidence makes it current. Approvals attached to an older
evidence ID do not approve the new package.

## Required roles

| Milestone | Required role or roles |
|---|---|
| M0 | `project_owner` |
| M1 | `engineering_reviewer` |
| M2 | `evaluation_reviewer`, `human_annotation_lead` |
| M3 | `data_reviewer` |
| M4 | `model_reviewer` |
| M5 | `deployment_reviewer` |
| M6 | `project_owner`, `safety_reviewer` |

Roles are governance labels recorded locally. Organizations remain responsible
for mapping them to authorized people.

## M0: specification approval

M0 confirms that scope, terminology, labeling rules, evaluation rubric,
no-API constraint, and acceptance criteria are understood and approved.

```bash
PYTHONPATH=src python -m tokencheck milestone evidence M0 \
  --artifact docs/requirements.md \
  --artifact docs/specification/labeling-guide.md \
  --artifact docs/specification/evaluation-rubric.md \
  --artifact docs/specification/success-criteria.md \
  --summary "initial specification package" \
  --submitted-by engineer
```

Review the returned evidence ID, then approve that exact ID:

```bash
PYTHONPATH=src python -m tokencheck milestone approve M0 \
  --evidence-id <sha256> --role project_owner \
  --actor owner --decision "approved after review"
```

## M1: real-model token verification

A golden fixture stores messages, tokenizer identity/revision, chat-template
hash, expected input count, token-ID hash, and reviewer. Capture fixtures only
after confirming the local model assets are the intended immutable revision.

```bash
PYTHONPATH=src python -m tokencheck tokens capture-fixture \
  --model huggingface-local --model-path /absolute/local/model \
  --revision immutable-revision --context-window 8192 \
  --fixture-id unicode-001 --reviewed-by reviewer \
  --prompt "café 🚀" --output token-fixtures.jsonl

PYTHONPATH=src python -m tokencheck tokens verify-fixtures \
  --model huggingface-local --model-path /absolute/local/model \
  --revision immutable-revision --context-window 8192 \
  --fixtures token-fixtures.jsonl
```

Verification fails if identity, revision, template, count, token IDs,
repeatability, or generator-consumed IDs differ. Include the passing report and
fixture file in M1 evidence. The bundled echo-model result is an engineering
test and does not approve a production target model.

## M2: evaluator and human-label validation

M2 requires a human gold set. Annotators work independently and use pseudonymous
IDs. Each annotation identifies a sample, claim, label, evidence IDs,
confidence, and notes.

```bash
PYTHONPATH=src python -m tokencheck annotation add \
  --input annotation-a.json
PYTHONPATH=src python -m tokencheck annotation add \
  --input annotation-b.json
PYTHONPATH=src python -m tokencheck annotation agreement
```

An adjudication references at least two independent annotation UUIDs for the
same claim and records a final label, evidence, adjudicator, and rationale:

```bash
PYTHONPATH=src python -m tokencheck annotation adjudicate \
  --input adjudication.json
```

Evaluator predictions are JSONL records containing `claim_id` and
`hallucination_probability`. The calibration configuration sets minimum sample
count, maximum Brier score, maximum expected calibration error, minimum human
kappa, and which claim labels count as positive.

```bash
PYTHONPATH=src python -m tokencheck annotation calibrate \
  --predictions evaluator-predictions.jsonl \
  --config calibration-gate.json
```

Calibration uses adjudicated labels only. A failing threshold produces a
non-zero command exit and must not become M2 evidence claiming success.

## Checking gate status

```bash
PYTHONPATH=src python -m tokencheck milestone status
PYTHONPATH=src python -m tokencheck milestone status M2
```

## What evidence does not prove

A checksum proves that reviewed bytes have not changed. It does not prove the
review was competent, the evidence source was authoritative, or the selected
test distribution represents future use. Approval remains a human governance
decision supported by technical evidence.
