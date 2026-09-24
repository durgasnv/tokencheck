# Offline training, hardware, and artifact integrity

## What “offline” means in TokenCheck

Offline execution means the training workflow uses only files and libraries
already present on the machine. It does not call hosted inference, evaluation,
embedding, training, tracking, or dataset services.

TokenCheck's training runner:

- Loads a model and tokenizer from an absolute local directory.
- Disables remote model code.
- Enables offline modes for model and dataset libraries.
- Disables external experiment reporting and telemetry.
- Reads a local, checksummed JSONL training artifact.
- Writes a new local candidate directory.

Installing dependencies or copying licensed model files is a separate,
operator-controlled setup activity. For an air-gapped machine, use reviewed
wheel files and model assets transferred through the organization's approved
process.

## Why a manifest is necessary

A **manifest** describes an immutable collection of artifacts. It records file
names, record counts, provenance, gate evidence, and SHA-256 checksums.

A checksum is a content fingerprint. Changing one byte produces a different
digest with overwhelming probability. Before training, TokenCheck verifies:

1. The training manifest's content hash.
2. The hash referenced by the run configuration.
3. The selected SFT or DPO file's checksum.
4. The declared and actual row counts.
5. The required fields in every row.

These checks prevent accidental substitution, stale configuration, incomplete
copying, and undetected edits. A checksum proves content identity; it does not
prove that the content is correct or safe.

## Qualification and gate lineage

The training manifest points back to approved M2 and M3 evidence:

- M2 establishes evaluator calibration and human-label evidence.
- M3 establishes dataset provenance, integrity, split isolation, and review.

Gold records reference a human-adjudication artifact hash. Silver records
reference a calibrated evaluator-consensus artifact hash. The trusted label and
its supporting evidence therefore travel together through dataset and training
manifests.

## Atomic output staging

Training can be interrupted by an exception, power loss, or out-of-memory
condition. An incomplete directory must not appear to be a finished candidate.

TokenCheck trains into a temporary sibling directory. After successful
training, tokenizer saving, metric collection, and artifact hashing, the staged
directory is atomically moved to the configured candidate path. The final path
must not already exist.

The output path cannot be inside the base or active model directory. This
protects immutable inputs and prevents a training job from overwriting the
currently deployed model.

## Reproducible environments

Model behavior can change with library versions, device kernels, precision,
and hardware. A reproducible run should capture:

- Python, Torch, Transformers, Datasets, Accelerate, PEFT, and TRL versions.
- Operating system and accelerator-driver versions.
- CPU, RAM, GPU model, and VRAM.
- Model, tokenizer, adapter, dataset, and code revisions.
- Random seed and every training hyperparameter.
- Numerical precision and quantization settings.
- Produced artifact hashes and numeric metrics.

The optional dependency bounds in `pyproject.toml` identify a compatible
family, but a released experiment should additionally preserve an exact lock
file or offline wheel set.

## CPU, RAM, GPU, and VRAM

**CPU** executes general program logic and can train small models slowly.

**RAM** holds process data on the host. Loading or preprocessing a large model
can exhaust RAM even when a GPU is used.

**GPU** performs highly parallel tensor operations used in model training.

**VRAM** is memory located on the GPU. It holds model weights, activations,
gradients, optimizer state, and temporary tensors.

Memory use depends on more than parameter count. Important contributors are:

- Full fine-tuning versus LoRA.
- Numeric precision and quantization.
- Sequence length.
- Per-device batch size.
- Gradient accumulation and checkpointing.
- Optimizer and model architecture.

An out-of-memory error can often be addressed by reducing batch size or
sequence length, enabling gradient checkpointing, or using LoRA. Each change can
affect speed or model quality and must be recorded.

## Numerical precision

Common formats include:

- `float32`: broad numerical range with high memory use.
- `float16`: lower memory use but a smaller numerical range.
- `bfloat16`: lower memory use with a wider range than `float16`, when hardware
  supports it.
- Low-bit integer formats: primarily used for quantized weights and specialized
  training or inference workflows.

Precision affects compatibility, speed, memory, and numerical stability. A run
should never silently change precision between candidate comparisons.

## Understanding training outputs

The candidate directory contains model or adapter files, tokenizer files,
trainer checkpoints where configured, and `training-result.json`. The result
records configuration identity, training-manifest identity, numeric metrics,
and hashes for produced files.

Typical trainer metrics include loss, runtime, processed samples, or throughput.
They answer “did optimization run?” rather than “is this model trustworthy?”
Correctness, hallucination, safety, and usefulness require separate evaluation.

## Common failures

**Dependency missing:** Install the reviewed local training environment; do not
let the runtime fetch packages automatically.

**Manifest or artifact checksum mismatch:** Stop. Rebuild or reapprove the
artifact instead of editing the recorded hash.

**Zero selected records:** The approved export has no examples for the chosen
method. Do not launch an empty run.

**Output already exists:** Choose a new candidate directory. Existing artifacts
must not be silently overwritten.

**Out of memory:** Reduce resource settings or choose a smaller local model, then
record and re-review the changed configuration.

**Training succeeds but evaluation regresses:** Reject the candidate and retain
the incumbent model. Successful execution never overrides promotion gates.
