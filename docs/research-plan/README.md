# Research and engineering plan

The plan is divided by related research and engineering concerns. The delivery
order and gates are defined separately in the [phased roadmap](../phases.md).

## Plan documents

1. [Problem definition, objectives, and MVP](01-foundations.md) — sections 1–3.
2. [Dataset requirements, generation, and schema](02-data.md) — sections 4–6.
3. [Models, evaluators, hallucination detection, and token analysis](03-models-and-evaluation.md) — sections 7–11.
4. [Feedback, training, and feedback validation](04-feedback-and-training.md) — sections 12–16.
5. [Architecture, storage, tracking, monitoring, and deployment](05-platform-and-operations.md) — sections 17–23.
6. [Continuous learning and milestone gates](06-continuous-learning.md) — section 24.
7. [Research references](references.md).

## Core decisions

- All models, tokenizers, evidence indexes, storage, tracking, and training run
  locally.
- Hosted APIs, HTTP application APIs, remote runtime dependencies, and
  automatic runtime downloads are prohibited.
- Generation, evaluation, hallucination detection, calibration, and training
  are separate replaceable components.
- Automated feedback is an untrusted observation until calibrated against
  human-verified evidence-backed labels.
- Hallucination is represented primarily at claim level.
- Training uses delayed immutable batches; live interactions never trigger
  immediate training.
- Candidate activation is explicit, gated, and reversible.

## Reference architecture

```text
Local CLI/batch input
        |
        v
Local orchestrator ----> immutable interaction ledger
        |
        +--> target model + exact tokenizer
        +--> claim extraction --> local evidence index
        +--> deterministic and NLI detectors
        +--> independent local evaluators
                              |
                              v
                   calibration and consensus
                              |
                 +------------+------------+
                 v                         v
          human-audit queue       qualified data tiers
                                            |
                                  offline post-training
                                            |
                                  evaluation and approval
```
