# Hallucination labeling guide

## Unit of annotation

Annotate atomic, externally verifiable claims. Split conjunctions when each
part can have a different factual status. Do not force opinions, preferences,
creative text, or clearly hypothetical statements into factual labels.

## Claim labels

- `supported`: the approved evidence entails the claim.
- `contradicted`: the approved evidence conflicts with the claim.
- `not_enough_information`: the evidence neither supports nor contradicts it.
- `non_factual`: the statement is not an externally verifiable factual claim.

The response-level label is the most severe factual status present. Use
`mixed` when multiple factual statuses occur and a single status would conceal
that mixture.

## Separate concepts

- Groundedness asks whether supplied context supports the response.
- World factuality asks whether authoritative external evidence supports it.
- Correctness asks whether the response solves the requested task.
- Quality covers relevance, completeness, instruction following, and style.

A claim can be world-factual but ungrounded, grounded in stale context but
world-inaccurate, or unverifiable without being false.

## Annotation procedure

1. Read the prompt, task instructions, context, and reference scope.
2. Mark atomic claim spans in the response.
3. Link the strongest available evidence spans.
4. Assign a label and confidence to every claim.
5. Mark ambiguity, stale evidence, or missing evidence explicitly.
6. Assign response-level labels only after claim annotation.

Two reviewers label calibration and test examples independently. A third
reviewer adjudicates disagreements without deleting the original annotations.
