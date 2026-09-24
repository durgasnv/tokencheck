# TokenCheck process handbook

This folder explains how TokenCheck works for readers who are new to machine
learning systems. The guides introduce technical terms when they first appear,
then connect those terms to the files and commands implemented in this
repository.

TokenCheck is local-only. It does not use hosted model APIs, expose an HTTP API,
download models at runtime, or send telemetry to remote services.

## Recommended reading order

1. [Technical glossary](01-technical-glossary.md)
2. [Interaction generation and token counting](02-interaction-and-token-process.md)
3. [Automated evaluation and hallucination detection](03-evaluation-process.md)
4. [Dataset construction and qualification](04-dataset-process.md)
5. [Post-training preparation](05-post-training-process.md)
6. [Deployment and monitoring](06-deployment-and-monitoring-process.md)
7. [Controlled continuous learning](07-continuous-learning-process.md)
8. [Operator runbook](08-operator-runbook.md)
9. [Milestone validation and approval](09-milestone-validation.md)
10. [Local training execution](10-local-training-execution.md)
11. [Target-model selection and M1 verification](11-target-model-and-m1-process.md)

For deeper explanations of SFT, completion-only loss, LoRA, QLoRA, DPO,
hardware memory, and offline artifact integrity, use the separate
[machine-learning training guides](../learning-guides/README.md).

## Lifecycle overview

```text
Prompt
  -> local generation
  -> exact model-specific token measurement
  -> immutable interaction record
  -> claim extraction and local evidence evaluation
  -> confidence, disagreement, and eligibility decision
  -> qualified and versioned dataset
  -> SFT/DPO export
  -> explicitly launched offline training
  -> frozen evaluation and replay
  -> explicit approval
  -> verified local activation or rollback
```

## Safety principle

Automated feedback is a measurement, not ground truth. A model may confidently
produce incorrect feedback. TokenCheck therefore stores evidence, individual
evaluator judgments, confidence, disagreement, provenance, and human approvals
instead of trusting one score.

## Implementation boundary

The repository currently includes the workflow, storage, validation, export,
deployment, and continuous-learning control layers. Its bundled `echo` model
is an engineering fixture. Real model evaluation and training require manually
provisioned local weights, the correct tokenizer, compatible local libraries,
and approved human calibration data.
