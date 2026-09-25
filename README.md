# TokenCheck

TokenCheck is a research and engineering project for measuring and improving
language-model responses through local generation, model-aware token analysis,
automated feedback, hallucination detection, and controlled post-training.

The project treats model-generated feedback as an untrusted signal. Automated
evaluations must be checked against evidence, independent detectors, evaluator
agreement, and human-verified calibration data before they can be used for
training.

## Project constraints

- All models and tokenizers run locally.
- Hosted model APIs are not used.
- The application does not expose or depend on an HTTP API.
- Components communicate through in-process Python interfaces, local queues,
  files, and command-line workflows.
- User feedback is not required for the core training loop.
- Human-reviewed samples are still required to validate automated evaluators.
- Training is performed in controlled, versioned batches rather than directly
  from live interactions.
- Nothing is pushed to a remote repository unless explicitly requested.
- Commits use focused, single-line conventional commit messages and never add
  the user as a co-author or collaborator.

## Documentation

- [Project requirements](docs/requirements.md)
- [Phased delivery roadmap](docs/phases.md)
- [Research and engineering plan](docs/research-plan/README.md)
- [Dataset and storage schema](docs/data-schema.md)
- [Implementation status](docs/implementation-status.md)
- [Beginner-oriented process handbook](docs/process-guides/README.md)
- [Machine-learning training guides](docs/learning-guides/README.md)

## Proposed workflow

```text
User prompt
    -> Local target model
    -> Model-specific token counter
    -> Claim extraction and evidence retrieval
    -> Local evaluator ensemble and hallucination detector
    -> Calibrated scores, feedback, confidence, and abstention
    -> Versioned interaction store
    -> Validated training dataset
    -> Offline post-training
    -> Evaluation, approval, and local deployment
```

Implementation should begin only after the research plan, label taxonomy,
schema, evaluation rubric, and acceptance criteria have been approved.

## Implemented local foundation

Phases 0–3 now include typed records, an append-only SQLite interaction ledger,
content-addressed artifacts, exact reference tokenization, local generation
interfaces, offline-only Hugging Face adapters, batch/interactive CLI commands,
and baseline reports. The bundled echo model is a deterministic engineering
fixture, not a quality model.

Run directly from the repository:

```bash
PYTHONPATH=src python -m tokencheck doctor
PYTHONPATH=src python -m tokencheck tokens inspect --prompt "Hello"
PYTHONPATH=src python -m tokencheck interact --prompt "Hello" --request-id demo-1
PYTHONPATH=src python -m tokencheck generate \
  --input examples/prompts.jsonl --output var/generated.jsonl
PYTHONPATH=src python -m tokencheck baseline --output var/baseline.md
pytest
```

To use a manually provisioned Hugging Face checkpoint after installing the
optional local dependencies:

```bash
PYTHONPATH=src python -m tokencheck interact \
  --model huggingface-local \
  --model-path /absolute/local/model/path \
  --revision immutable-local-revision \
  --context-window 8192 \
  --device cpu \
  --prompt "Hello"
```

The adapter uses offline loading and does not permit remote model code.

Before selecting a real target, capture local capacity and qualify manually
provisioned assets:

```bash
PYTHONPATH=src python -m tokencheck hardware inspect \
  --output var/hardware-report.json
PYTHONPATH=src python -m tokencheck models qualify \
  --candidate local-model-candidate.json \
  --hardware var/hardware-report.json \
  --output var/model-qualification.json
PYTHONPATH=src python -m tokencheck models benchmark \
  --suite examples/benchmark-suite.jsonl \
  --output var/model-benchmark.json \
  --benchmark-id target-baseline-001 \
  --model huggingface-local --model-path /absolute/path/to/model \
  --qualification var/model-qualification.json \
  --revision immutable-revision --context-window 4096
```

Use [the candidate template](configs/models/candidate-template.json) and follow
the [target-model and M1 guide](docs/process-guides/11-target-model-and-m1-process.md).

## Evaluation and dataset commands

All inputs below are local JSONL files; no hosted API or runtime download is
used.

```bash
PYTHONPATH=src python -m tokencheck evaluate <interaction-id> \
  --evidence local-evidence.jsonl
PYTHONPATH=src python -m tokencheck dataset build \
  --input qualified-records.jsonl --output datasets/release \
  --name local-release --version 1
PYTHONPATH=src python -m tokencheck dataset synthesize \
  --input qualified-records.jsonl --output datasets/synthetic.jsonl
PYTHONPATH=src python -m tokencheck training export \
  --dataset-manifest datasets/release/manifest.json \
  --milestone-registry var/milestones \
  --output datasets/training --name local-training --version 1
```

Training export reads only the checksummed files named by the frozen dataset
manifest. It requires approved M2 evaluator-calibration evidence, approved M3
dataset evidence, and qualification hashes for every gold or silver record.
After provisioning the optional dependencies and local weights, validate and
explicitly run a local job with:

```bash
PYTHONPATH=src python -m tokencheck training dry-run \
  --config local-training-config.json --active-model-dir models/active
PYTHONPATH=src python -m tokencheck training run \
  --config local-training-config.json --active-model-dir models/active
```

See the [local training execution guide](docs/process-guides/10-local-training-execution.md).

## Deployment and learning-cycle commands

```bash
PYTHONPATH=src python -m tokencheck monitor
PYTHONPATH=src python -m tokencheck deployment register --help
PYTHONPATH=src python -m tokencheck deployment verify <candidate-id>
PYTHONPATH=src python -m tokencheck deployment activate <candidate-id> \
  --approved-by reviewer --reason "all protected gates passed"
PYTHONPATH=src python -m tokencheck deployment rollback \
  --approved-by reviewer --reason "protected metric regression"
PYTHONPATH=src python -m tokencheck audit select --help
PYTHONPATH=src python -m tokencheck cycle create cycle-001 \
  --actor operator --reason "start approved learning batch"
PYTHONPATH=src python -m tokencheck cycle advance --help
```

Cycle commands only record validated state transitions. They do not launch
training or deployment automatically.
