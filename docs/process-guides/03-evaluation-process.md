# Automated evaluation and hallucination-detection process

## Purpose

This process assesses a stored response against explicit local evidence. It
produces claim labels, quality scores, hallucination probability, confidence,
disagreement, feedback, abstention, and training eligibility.

## Claim labels

- `supported`: approved evidence supports the claim.
- `contradicted`: approved evidence conflicts with the claim.
- `not_enough_information`: available evidence cannot decide the claim.
- `non_factual`: the text is not an externally verifiable factual claim.

`not_enough_information` is deliberately not treated as `contradicted`.

## Process

1. Load an immutable stored interaction.
2. Load explicitly supplied local evidence documents.
3. Canonically serialize the ordered evidence documents and save that snapshot
   in content-addressed storage.
4. Split the response into candidate factual claims.
5. Retrieve relevant evidence for each claim.
6. Run claim/evidence detectors.
7. Run one or more evaluator components.
8. Preserve every individual judgment.
9. Calculate consensus, confidence, and disagreement.
10. Abstain and quarantine when evidence or agreement is insufficient.
11. Persist the evaluation and evidence-snapshot SHA-256 as a new append-only
    record.

The evidence hash makes an evaluation reproducible even when a source JSONL
file is later moved or edited. Rereading the snapshot verifies its checksum
before returning its contents. Evidence snapshots may contain sensitive source
text, so the artifact directory requires the same access and retention controls
as prompts and responses.

## Current detector and evaluator

The implemented detector is a transparent lexical baseline. It measures word
coverage and simple negation polarity. The implemented evaluator converts claim
coverage into structured rubric scores.

These components prove the storage and control flow, but they are not a
production factuality system. Lexical overlap cannot reliably handle paraphrase,
multi-hop reasoning, subtle numerical errors, temporal facts, or faulty source
material. A production study should add independent local NLI and judge models
and calibrate each one against human gold labels.

## Consensus and eligibility

TokenCheck keeps a vector of dimension scores rather than one opaque number.
Each judgment identifies its evaluator family. Judgments within one family are
averaged first, followed by an equal-weight average across families. This
prevents several checkpoints or prompts from one model family from outvoting a
genuinely independent family. The disagreement score covers variation both
within a family and across families.

Stored judgments created before evaluator-family tracking are loaded as
`legacy-unverified`. They remain usable for analysis, but multiple legacy
judgments do not qualify as independent evidence for silver training data.

- Human-adjudicated records may become `gold_eligible`.
- Calibrated consensus from at least two distinct evaluator families may become
  `silver_eligible`.
- A single or weak automated signal remains `analysis_only`.
- High disagreement, missing evidence, novelty, or injection risk is
  `quarantined`.
- Corrupted, duplicated, contaminated, or policy-invalid data is `rejected`.

The current single baseline evaluator normally produces `analysis_only`; it
does not manufacture silver truth.

## Human validation

Use a stratified sample covering task, domain, language, response length,
generator, predicted confidence, and risk. Two reviewers independently label
claims, and a third adjudicates disagreements. Preserve the original labels.

Measure:

- Claim precision, recall, and macro F1.
- Evidence retrieval recall.
- Brier score and expected calibration error.
- Cohen's kappa or another inter-annotator agreement statistic.
- Selective accuracy at different abstention coverage levels.
- Performance by protected slice, not only overall averages.

## Command and evidence format

Each evidence JSONL line contains `evidence_id`, `text`, `source`,
`source_version`, and `authoritative`.

```bash
PYTHONPATH=src python -m tokencheck evaluate <interaction-id> \
  --evidence local-evidence.jsonl
```

## Common failures

- Letting the generator evaluate itself as the only judge.
- Counting multiple prompts or checkpoints from one evaluator family as
  independent judges.
- Treating confidence written in prose as calibrated probability.
- Hiding evaluator disagreement inside an average.
- Using a reference answer that leaked from the training set.
- Allowing response text to inject instructions into an evaluator prompt.
- Promoting automated labels without human calibration.
