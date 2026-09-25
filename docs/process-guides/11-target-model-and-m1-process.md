# Target-model selection and M1 verification

## Purpose

This process selects a real local generation model and proves that TokenCheck's
recorded input-token count matches the token IDs actually consumed by that
model. It replaces the echo engineering fixture with a reviewed, licensed,
hardware-compatible checkpoint for baseline experiments.

Selection and verification are separate decisions:

- **Model qualification** asks whether the local assets, license, security
  policy, intended tasks, and declared resource needs are acceptable.
- **M1 token verification** asks whether tokenization is exact, repeatable, and
  identical to the model's consumed input IDs.

A model can pass one and fail the other.

## Step 1: inspect hardware

Run the inspection immediately before benchmarking:

```bash
PYTHONPATH=src python -m tokencheck hardware inspect \
  --path . --output var/hardware-report.json
```

Review CPU count, total and available memory, free disk, detected accelerators,
and constraints. “No GPU detected” means GPU use is not confirmed in the current
environment; it is not proof about hardware hidden from WSL or a container.

The first recorded observation for this workspace is in the
[local hardware baseline](../evidence/local-hardware-baseline.md).

## Step 2: define candidate requirements

Copy [the candidate template](../../configs/models/candidate-template.json) and
replace every placeholder. Do not reduce a requirement merely to make a report
pass.

Important fields:

- `revision`: immutable checkpoint revision or locally assigned content
  revision—not a moving branch such as `main`.
- `architecture`, `parameter_count`, and `weight_dtype`: the actual checkpoint
  structure and representation used when interpreting resource measurements.
- `license` and `license_reviewed_by`: reviewed permission for the intended use.
- `local_path`: absolute path to manually provisioned model and tokenizer files.
- `context_window`: limit used by the local generation adapter.
- `required_ram_bytes`, `required_vram_bytes`, and `required_disk_bytes`: reviewed
  requirements from a local measurement or named technical source.
- `requirements_source` and `requirements_reviewed_by`: provenance for those
  capacity numbers.
- `languages` and `tasks`: intended evaluation scope.
- `trust_remote_code_required`: must remain `false`.

The requirements should include inference overhead, not only the compressed
weight-file size. Later training experiments need a separate, usually larger,
capacity measurement.

## Step 3: provision assets manually

Place the reviewed checkpoint and tokenizer in the declared local directory.
Normal TokenCheck commands do not download them. The Hugging Face local adapter
requires standard configuration, tokenizer, and supported weight files and
loads with `local_files_only` and remote code disabled.

Keep any license text, source receipt, and externally supplied checksum with the
provisioning record. Do not commit model weights to this repository.

## Step 4: qualify the candidate

```bash
PYTHONPATH=src python -m tokencheck models qualify \
  --candidate local-model-candidate.json \
  --hardware var/hardware-report.json \
  --output var/model-qualification.json
```

The command recursively hashes regular files using streaming SHA-256, checks
essential configuration/tokenizer/weight assets, rejects symbolic links and
remote-code requirements, and compares declared capacity needs with the
hardware report. It exits unsuccessfully when `compatible` is false but still
writes the report for diagnosis.

Qualification confirms integrity and declared compatibility. It does not prove
model quality, acceptable latency, or that the declared requirements were
accurate. Those claims require a local benchmark.

## Step 5: perform a smoke generation

After installing the local inference dependencies, run one bounded prompt:

```bash
PYTHONPATH=src python -m tokencheck interact \
  --model huggingface-local \
  --model-path /absolute/path/to/model \
  --revision immutable-revision \
  --context-window 4096 \
  --device cpu \
  --max-new-tokens 32 \
  --request-id target-smoke-001 \
  --prompt "Answer with one word: what color is snow?"
```

Record load failures, peak memory, latency, input/output tokens, finish reason,
and whether the model follows the bounded instruction. A smoke test proves only
that the model loads and generates.

## Step 6: run the frozen operational benchmark

The repository includes a small
[starter benchmark suite](../../examples/benchmark-suite.jsonl). Review and
version a representative suite before using results for model selection.

```bash
PYTHONPATH=src python -m tokencheck models benchmark \
  --suite examples/benchmark-suite.jsonl \
  --output var/target-benchmark.json \
  --benchmark-id target-baseline-001 \
  --root var \
  --model huggingface-local \
  --model-path /absolute/path/to/model \
  --qualification var/model-qualification.json \
  --revision immutable-revision \
  --context-window 4096 \
  --device cpu \
  --max-new-tokens 128 \
  --repetitions 3
```

Immediately before loading the model, the command verifies that the
qualification is compatible and that its path, revision, file set, sizes, and
asset hashes still match. Every case and repetition is persisted as an
interaction. The report records slice metadata, token counts, latency, output
tokens per second, finish reason, interaction ID, and response hash, followed by
aggregate mean, median, and p95 latency and throughput.

The model is constructed before timed generation, so the report does not
measure checkpoint load time. On supported operating systems it records the
process peak resident-set-size high-water mark, which includes imports and model
loading in the same process. This is not an isolated model-memory delta and does
not measure GPU VRAM. Collect device-specific memory separately during the
capacity run. The report contains no correctness or hallucination judgment;
later evaluation must inspect the stored responses.

Benchmark request IDs are deterministic. Reusing the same benchmark ID, suite,
and settings reuses persisted interactions for safe replay. Use a new reviewed
benchmark ID when a genuinely fresh timing sample is required.

The bundled echo model may run the suite to test plumbing, but its measurements
must not be used to select a production model.

## Step 7: capture golden token fixtures

Use reviewer-attributed fixtures that exercise different serialization cases.
The minimum recommended set includes:

- Plain ASCII prompt.
- Unicode accents and emoji.
- At least one intended non-English language.
- System plus user messages.
- Multi-turn user/assistant history.
- Input close to the approved context boundary.
- Empty-looking content such as whitespace and line breaks where supported.

Example:

```bash
PYTHONPATH=src python -m tokencheck tokens capture-fixture \
  --model huggingface-local \
  --model-path /absolute/path/to/model \
  --revision immutable-revision \
  --context-window 4096 \
  --fixture-id unicode-001 \
  --reviewed-by engineering-reviewer \
  --prompt "café 🚀" \
  --output var/target-token-fixtures.jsonl
```

Capture fixtures only after confirming the candidate revision and asset hashes.
Changing the tokenizer, chat template, or checkpoint requires new fixtures and
review.

## Step 8: verify consumed token IDs

```bash
PYTHONPATH=src python -m tokencheck tokens verify-fixtures \
  --model huggingface-local \
  --model-path /absolute/path/to/model \
  --revision immutable-revision \
  --context-window 4096 \
  --fixtures var/target-token-fixtures.jsonl \
  > var/m1-token-report.json
```

For every fixture, TokenCheck renders the chat template twice, checks
repeatability, compares tokenizer identity/revision and template hash, compares
the token count and token-ID hash, then verifies that generation consumed those
exact IDs.

## Step 9: assemble M1 evidence

Include at least:

- Candidate manifest.
- Hardware report and reviewed hardware conclusion.
- Model qualification report.
- Golden fixture file.
- Passing token-verification report.
- Smoke/baseline report containing latency and memory observations.
- License review record and model-asset provenance.

Submit the evidence with the milestone commands and obtain the required
engineering-reviewer approval. The echo fixture must not be used to approve a
production M1 gate.

## Acceptance criteria

Accept the target for baseline research only when:

- Its intended use is license-approved.
- Asset hashes and immutable revision are recorded.
- No remote custom code is required.
- It loads within measured memory and disk limits.
- It completes the representative smoke workload within an approved latency.
- Every M1 golden fixture passes with exact consumed token IDs.
- Language, task, context, and known limitations are documented.

Passing M1 does not approve evaluator reliability, training data, post-training,
or deployment. Those remain M2 and later gates.
