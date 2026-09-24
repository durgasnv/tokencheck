# Local hardware baseline

## Inspection record

- Inspection date: 2026-09-24 UTC
- Command: `PYTHONPATH=src python -m tokencheck hardware inspect`
- Environment: Linux under WSL2, x86-64
- Python: 3.12.3
- Logical CPUs visible to WSL: 16
- Total memory visible to WSL: 8,181,186,560 bytes, approximately 7.62 GiB
- Available memory during inspection: approximately 6.1 GiB
- Workspace disk capacity: approximately 474.7 GiB
- Workspace free disk during inspection: approximately 128 GiB
- Supported NVIDIA accelerators detected inside WSL: none
- Network required for inspection: no

Memory availability and free disk are observations at one point in time. They
must be measured again before a benchmark or training run.

## Interpretation

The inspection did not find `nvidia-smi` in the supported locations and did not
receive an NVIDIA device report. This means GPU inference and training are not
currently confirmed inside the TokenCheck WSL environment. It does not prove
that the Windows host has no GPU; WSL GPU drivers or device exposure may be
missing.

The memory available to WSL is below 16 GiB. Initial model experiments should
therefore use a small checkpoint, short context, batch size one, and conservative
generation limits. Full-parameter training should not be assumed feasible.
Even LoRA training may be slow or fail for a model that does not fit comfortably
with activations and optimizer state.

## Selection constraints

For the first MVP benchmark, screen decoder-only instruction models in the
approximately 0.5–1.0 billion parameter range, with a maximum initial context
window of 4,096 tokens and CPU execution. This is a candidate-search boundary,
not a claim that every model in the range will fit. Checkpoint dtype,
architecture, tokenizer, runtime overhead, and current WSL memory availability
can make a nominally small model unsuitable.

Do not advance a candidate merely because its parameter count falls in this
range. It must load and generate locally while leaving adequate memory margin,
and its measured latency must be acceptable for the baseline study. If no
candidate meets those conditions, reduce the size or context requirement rather
than relying on swapping or memory exhaustion.

Before accepting a target model:

1. Confirm its license permits the intended evaluation and post-training use.
2. Manually provision the exact model and tokenizer revision.
3. Record locally measured RAM, VRAM, disk, latency, and peak-memory needs.
4. Require `trust_remote_code_required: false`.
5. Run `tokencheck models qualify` against a fresh hardware report.
6. Start with a one-prompt load and generation check.
7. Run the M1 multilingual, Unicode, multi-turn, and boundary token fixtures.

No model has been selected by this document. A candidate should be chosen only
after its local assets and actual resource behavior are measured on this
machine.

## Reinspection command

```bash
PYTHONPATH=src python -m tokencheck hardware inspect \
  --path . --output var/hardware-report.json
```

The JSON report can be supplied directly to `tokencheck models qualify`. Because
it contains time-varying capacity values, the generated runtime report belongs
under `var/`; reviewed conclusions belong in versioned evidence documents such
as this one.
