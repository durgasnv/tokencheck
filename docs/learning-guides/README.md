# TokenCheck learning guides

This folder explains the machine-learning concepts behind TokenCheck's local
post-training implementation. It is intended for readers who are new to model
training but still introduces the correct technical vocabulary.

## Recommended reading order

1. [Supervised fine-tuning and completion-only loss](01-supervised-fine-tuning.md)
2. [Full fine-tuning, LoRA, and QLoRA](02-lora-and-qlora.md)
3. [Direct Preference Optimization](03-direct-preference-optimization.md)
4. [Offline training, hardware, and artifact integrity](04-offline-training-and-artifact-integrity.md)

For unfamiliar general terms, start with the
[technical glossary](../process-guides/01-technical-glossary.md).

## Concepts versus procedures

The learning guides answer questions such as:

- What does this training method do?
- Which data becomes a training target?
- What do rank, loss, gradient accumulation, and quantization mean?
- Why can a successful training run still produce a worse model?
- How do manifests and checksums protect the workflow?

The [process handbook](../process-guides/README.md) describes TokenCheck's
implemented procedures, commands, gates, and operator responsibilities. In
particular, use the
[local training execution guide](../process-guides/10-local-training-execution.md)
when preparing an actual configuration.

## Current implementation boundary

TokenCheck currently supports explicit local LoRA or full-parameter SFT and DPO
execution. It does not yet implement QLoRA. The bundled echo generator is only
an engineering fixture; meaningful training requires manually provisioned
model weights, qualified data, approved evidence, compatible local libraries,
and suitable hardware.

Training is never triggered directly by a live interaction. A candidate must
remain inactive until it passes frozen evaluation, protected-slice checks,
replay, human review, and the relevant promotion and deployment gates.
