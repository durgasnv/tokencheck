# Dataset construction and qualification process

## Purpose

This process transforms explicitly provisioned local records into reproducible
train, validation, and test artifacts. It controls provenance, licensing,
duplicates, source concentration, synthetic data, and split leakage.

## Required record fields

Each input record identifies its record ID, source, source version, original
source record, source group, license, task, language, prompt, response, and
training eligibility. References, evidence, and evaluation IDs are included
when available.

`source_group` represents records that must stay together. Examples include
questions derived from the same document, variants of the same prompt, or a
synthetic response and its parent.

## Process

1. Manually provision and license-review source files.
2. Validate every JSONL record against the strict schema.
3. Calculate a content hash over prompt, response, and reference.
4. Remove exact duplicates.
5. Apply the configured maximum contribution per source.
6. Assign an entire source group to one deterministic split.
7. Sort records to make output stable.
8. Write train, validation, and test JSONL artifacts.
9. Store SHA-256, record count, source distribution, and eligibility counts.
10. Write an immutable manifest and human-readable data card.

## Synthetic hallucinations

TokenCheck can create deterministic quantity changes and negation insertions.
Every synthetic record has `synthetic=true`, a `corruption_type`, and a
`parent_record_id`. Synthetic data must be analyzed separately because a
detector may learn the transformation style instead of real hallucination.

The current corruptions are small engineering baselines. Future transformations
should cover entities, dates, attribution, citations, unsupported elaboration,
omissions, and invalid reasoning, with human review per corruption type.

## Commands

```bash
PYTHONPATH=src python -m tokencheck dataset synthesize \
  --input qualified-records.jsonl --output datasets/synthetic.jsonl

PYTHONPATH=src python -m tokencheck dataset build \
  --input qualified-records.jsonl \
  --output datasets/release-v1 \
  --name local-release --version 1 \
  --max-per-source 10000
```

## Validation

- Verify every artifact against the manifest checksum.
- Ensure one source group never appears in multiple splits.
- Run exact and semantic duplicate analysis before a formal release.
- Check public benchmark questions against training sources.
- Report label, source, task, language, and synthetic/natural distributions.
- Freeze the final test set before selecting models or thresholds.

## Common failures

- Assuming a public dataset license covers every underlying document.
- Splitting variants of the same source across train and test.
- Allowing one generator or dataset to dominate silver records.
- Removing synthetic provenance before training.
- Rebuilding a dataset under the same version with different content.
