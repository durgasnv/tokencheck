# Full fine-tuning, LoRA, and QLoRA

## Why parameter-efficient training exists

A language model can contain billions of numerical parameters. Full
fine-tuning calculates gradients and optimizer state for all of them. This can
require much more memory than inference because memory must hold weights,
activations, gradients, and optimizer values at the same time.

**Parameter-efficient fine-tuning**, or **PEFT**, updates a much smaller set of
new parameters while leaving most base-model weights frozen. The most common
method for language models is LoRA.

## LoRA

**Low-Rank Adaptation (LoRA)** adds small trainable matrices to selected model
layers. If a frozen weight matrix is `W`, LoRA learns two smaller matrices `A`
and `B` and applies an update conceptually similar to:

```text
effective weight = W + scale * (B × A)
```

The base matrix `W` remains unchanged. Only the adapter matrices are optimized
and saved. This usually produces a much smaller candidate artifact and makes
rollback straightforward: deactivate the adapter and use the unchanged base
model.

## Important LoRA settings

**Rank (`r`):** The inner dimension of the two adapter matrices. A larger rank
increases capacity, memory use, training time, and adapter size. It does not
guarantee better quality.

**Alpha:** A scaling value applied to the adapter update. Its effect is commonly
related to `alpha / rank`, although the exact implementation can vary.

**Dropout:** Randomly suppresses part of the adapter input during training. It
can reduce overfitting, especially on small datasets.

**Target modules:** Model layers that receive adapters. Attention projection
layers are common targets. TokenCheck currently requests all compatible linear
layers so the PEFT library performs architecture-aware selection.

**Bias:** Determines whether existing bias parameters are also trainable.
TokenCheck leaves them frozen.

## Full fine-tuning compared with LoRA

| Property | Full fine-tuning | LoRA |
|---|---|---|
| Updated parameters | Most or all model weights | Small adapter matrices |
| Training memory | High | Lower |
| Output size | A full checkpoint | Usually a small adapter |
| Rollback | Keep another full checkpoint | Remove or replace the adapter |
| Capacity to change behavior | High | Limited by adapter configuration |
| Risk of broad capability drift | Higher | Usually lower, but still present |

LoRA reduces resource requirements; it does not make untrusted data safe. Bad
labels, duplicated errors, evaluator bias, and contaminated examples can still
teach undesirable behavior.

## QLoRA

**Quantized LoRA (QLoRA)** stores the frozen base-model weights in a low-bit
representation, commonly four bits, while training LoRA adapters using higher
precision calculations where required. This can reduce memory significantly.

Quantization introduces additional choices:

- Quantization format and bit width.
- Computation data type, such as `bfloat16` or `float16`.
- Quantized optimizer choice.
- Which modules remain unquantized.
- Hardware and kernel compatibility.

QLoRA is not equivalent to loading an arbitrary quantized inference file and
starting training. The model architecture, quantization library, optimizer,
device, and PEFT preparation steps must all be compatible.

TokenCheck currently implements LoRA and full-parameter SFT/DPO execution. It
does **not** yet implement QLoRA. A configuration value describing a model as
quantized is provenance metadata, not authorization to perform quantized
training.

## Adapter identity and reproducibility

A usable adapter must remain linked to:

- Exact base-model revision and checksum.
- Exact tokenizer and chat-template revisions.
- Training dataset and qualification evidence hashes.
- LoRA configuration and target modules.
- Library versions, seed, hardware, and numerical precision.
- Training metrics and output artifact hashes.

An adapter trained for one base model must not be silently attached to another
revision, even if both models have the same display name.

## Choosing a starting configuration

For an initial experiment:

- Prefer LoRA over full fine-tuning when hardware is limited.
- Start with a small rank and one epoch.
- Use a conservative learning rate.
- Keep sequence length no larger than the validated task requires.
- Use gradient accumulation instead of an unsafe batch size.
- Compare against the unchanged base model on a frozen evaluation suite.

The correct settings depend on model architecture, dataset size, hardware, and
task. They must be treated as experiment variables rather than universal
defaults.
