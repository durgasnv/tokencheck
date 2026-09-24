# Local training execution

## Purpose

This process turns an approved training export into a local SFT or DPO model
candidate. It does not download a checkpoint, contact a hosted service, promote
the candidate, or declare that the candidate is better.

## Prerequisites

- A manually provisioned local causal-language-model checkpoint and tokenizer.
- An approved, verified training export containing at least one record for the
  selected method.
- A machine with enough RAM or VRAM for the checkpoint and configuration.
- Locally installed Torch, Transformers, Datasets, Accelerate, PEFT, and TRL.

When dependencies are supplied as an offline wheelhouse, install without an
index:

```bash
python -m pip install --no-index --find-links /absolute/path/to/wheels \
  -e ".[training]"
```

Dependency installation is an explicit setup operation. Normal TokenCheck
generation, evaluation, and training do not download assets.

## Configuration

Create `local-training-config.json`. Replace every placeholder with the exact
local value from the model and generated training manifest.

```json
{
  "method": "sft",
  "base_model": {
    "name": "local-model",
    "revision": "immutable-checkpoint-revision",
    "adapter_revision": null,
    "quantization": null,
    "runtime": "transformers",
    "runtime_version": "installed-version",
    "local_path": "/absolute/path/to/base-model"
  },
  "training_manifest_hash": "copy-manifest-hash-here",
  "training_manifest_path": "/absolute/path/to/training-manifest.json",
  "output_dir": "/absolute/path/to/new-candidate",
  "local_model_path": "/absolute/path/to/base-model",
  "max_sequence_tokens": 2048,
  "seed": 42,
  "use_lora": true,
  "epochs": 1.0,
  "learning_rate": 0.0001,
  "per_device_batch_size": 1,
  "gradient_accumulation_steps": 8,
  "lora_rank": 16,
  "lora_alpha": 32,
  "lora_dropout": 0.05,
  "dry_run": true
}
```

For DPO, set `method` to `dpo`. The selected `dpo.jsonl` must contain at least
one `prompt`, `chosen`, and `rejected` record. LoRA is the safer default for
limited hardware. Setting `use_lora` to `false` requests full-parameter
training and can require substantially more memory.

## Step 1: validate without loading weights

```bash
PYTHONPATH=src python -m tokencheck training dry-run \
  --config local-training-config.json \
  --active-model-dir /absolute/path/to/active-model
```

The report must show `launchable: true`. It also reports the verified artifact,
record count, dependency availability, model path, and configuration hash. A
false dependency value means the local environment is incomplete. A checksum
error means the approved export changed and must not be trained.

## Step 2: execute deliberately

Change `dry_run` to `false`, preserve every other reviewed value, and run:

```bash
PYTHONPATH=src python -m tokencheck training run \
  --config local-training-config.json \
  --active-model-dir /absolute/path/to/active-model
```

The output directory must not already exist and cannot be inside the base or
active model tree. Training occurs in a temporary sibling directory. A
successful job atomically moves that staged candidate to `output_dir`.

## Outputs

The candidate directory contains the adapter or trained model files produced by
TRL/Transformers, tokenizer files, checkpoints selected by the trainer, and
`training-result.json`. The result records:

- Configuration and training-manifest hashes.
- Training method and base-model revision.
- Numeric training metrics such as loss and runtime when reported.
- SHA-256 hashes for produced artifacts.
- Confirmation that network access was not required.

Training loss is an optimization diagnostic, not a quality score. The new
candidate remains inactive until it passes the frozen evaluation suite,
protected-slice comparisons, replay, M4 review, and later deployment gates.

## Important limitations

- QLoRA and quantized optimizer configuration are not implemented yet.
- SFT uses TRL's conversational prompt/completion format with completion-only
  loss; DPO uses the standard prompt/chosen/rejected format.
- Hardware capacity is not estimated automatically before model loading.
- A successful command proves execution and artifact integrity, not factuality
  improvement or safety.
