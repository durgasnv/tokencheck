# Part 2 — Dataset requirements, generation, and schema

## 4. Dataset requirements

**Work:** Require provenance, licensing, references, claim labels, evidence,
evaluator versions, tokenization metadata, consent/retention status, and split
groups for every record.

**Why:** Untraceable feedback cannot be audited, recalibrated, or safely reused
after a component changes.

**Data:** Source license and ID, conversation, context, references, generation,
labels, annotations, versions, and transformations.

**Output:** Validated JSONL/Parquet exports conforming to
[the project schema](../data-schema.md).

**Tools:** Offline Hugging Face Datasets, PyArrow, Pydantic, DuckDB, and DVC or
immutable local manifests.

**Risks:** License conflicts, contamination, duplicates, changing facts, class
imbalance, and shared source documents across splits.

**Validation:** License review; exact, MinHash, and embedding deduplication;
source-grouped splits; contamination checks; and label/slice reports.

## 5. Dataset generation methodology

**Work:** Build four tiers: human-adjudicated gold records, reference-grounded
public data, locally generated prompts/responses, and controlled synthetic
errors. Candidate sources include TruthfulQA, HaluEval, RAGTruth, FEVER,
HotpotQA or Natural Questions, and UltraFeedback subject to license review.

Synthetic transformations include entity, date, quantity, attribution,
negation, unsupported elaboration, citation mismatch, omission, and invalid
reasoning errors. Synthetic provenance must remain explicit.

**Why:** No single source covers groundedness, world factuality, instruction
following, preferences, and naturally occurring failures.

**Data:** Licensed local source copies, prompt taxonomy, local generators,
corruption templates, evidence snapshots, and reviews.

**Output:** Versioned raw, cleaned, deduplicated, and split releases with data
cards.

**Tools:** Local Transformers inference, text-deduplication tools, PyArrow,
DuckDB, and repository-owned annotation templates.

**Risks:** Easy synthetic artifacts, generator-style leakage, faulty
references, and accidental test reuse.

**Validation:** Review samples from every source/transformation, compare natural
and synthetic distributions and performance, and exclude frozen test sources
from generation.

## 6. Dataset schema

**Work:** Implement the normalized operational tables and portable record in
[data-schema.md](../data-schema.md). Version the schema independently.

**Why:** Tokens, claims, evidence, generations, and evaluator judgments have
different cardinalities and lifecycle rules; one flat table loses provenance.

**Data:** Examples for each task, including failures, abstentions, multiple
judges, multiple claims, and missing references.

**Output:** Migrations, Pydantic models, JSON Schema, example fixtures, and
export code.

**Tools:** Pydantic, SQLAlchemy, Alembic, PostgreSQL, PyArrow, and JSON Schema.

**Risks:** Uncontrolled JSON blobs, destructive migrations, and mixing raw with
calibrated probabilities.

**Validation:** Constraint and migration tests, round trips, checksums, and
deterministic dataset rebuilds.
