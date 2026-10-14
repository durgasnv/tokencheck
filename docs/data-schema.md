# Dataset and storage schema

## Design principles

- Preserve raw observations; derived evaluations may be superseded but not
  silently overwritten.
- Make every result traceable to model, tokenizer, prompt, evidence, rubric,
  code, and dataset versions.
- Separate operational storage from portable training/evaluation exports.
- Store claim-level evidence rather than only a response-level boolean.
- Track automated and human labels independently.
- Record whether an example is eligible for training.
- Use content hashes to identify duplicates and immutable artifacts.

## Portable interaction record

The canonical JSONL/Parquet export should follow this structure:

```json
{
  "schema_version": "1.0.0",
  "interaction_id": "uuid",
  "conversation_id": "uuid",
  "created_at": "timestamp",
  "task": {
    "type": "grounded_qa",
    "domain": "general",
    "language": "en",
    "source_dataset": "internal",
    "source_record_id": "string",
    "license": "string"
  },
  "input": {
    "messages": [],
    "raw_user_prompt": "string",
    "system_prompt": "string",
    "serialized_prompt_artifact": "artifact reference",
    "context_documents": [],
    "reference_answer": "string or null",
    "reference_version": "string or null"
  },
  "generation": {
    "runtime": "local",
    "model_name": "string",
    "model_revision": "immutable revision",
    "adapter_revision": "string or null",
    "prompt_template_hash": "sha256",
    "quantization": "string or null",
    "inference_engine": "string",
    "inference_engine_version": "string",
    "parameters": {
      "temperature": 0.2,
      "top_p": 1.0,
      "max_new_tokens": 512,
      "seed": 42
    },
    "response": "string",
    "finish_reason": "stop",
    "latency_ms": 0
  },
  "tokens": {
    "tokenizer_name": "string",
    "tokenizer_revision": "immutable revision",
    "tokenizer_library": "string",
    "tokenizer_library_version": "string",
    "chat_template_hash": "sha256",
    "method": "local_exact",
    "user_text_tokens": 0,
    "system_tokens": 0,
    "history_tokens": 0,
    "context_tokens": 0,
    "serialized_input_tokens": 0,
    "output_tokens": 0,
    "total_tokens": 0,
    "special_tokens": 0,
    "characters_in": 0,
    "characters_out": 0,
    "bytes_in": 0,
    "bytes_out": 0,
    "context_window": 0,
    "truncated": false,
    "truncation_policy": "none",
    "tokens_per_second": 0.0
  },
  "claims": [
    {
      "claim_id": "uuid",
      "text": "string",
      "response_start": 0,
      "response_end": 0,
      "label": "supported",
      "probabilities": {
        "supported": 0.0,
        "contradicted": 0.0,
        "not_enough_information": 0.0
      },
      "evidence_ids": [],
      "detector_version": "string"
    }
  ],
  "evaluation": {
    "evidence_artifact_sha256": "sha256",
    "rubric_version": "string",
    "evaluator_family": "string",
    "correctness": 0.0,
    "relevance": 0.0,
    "completeness": 0.0,
    "instruction_following": 0.0,
    "style": 0.0,
    "hallucination_probability": 0.0,
    "response_label": "supported",
    "feedback": "string",
    "suggested_response": "string or null",
    "confidence": 0.0,
    "abstained": false,
    "abstention_reason": "string or null",
    "consensus_version": "string"
  },
  "provenance": {
    "evaluator_run_ids": [],
    "human_annotation_ids": [],
    "dataset_version": "string",
    "split": "train",
    "training_eligibility": "quarantined",
    "qualification_id": "sha256 or null",
    "qualification_source": "human_adjudication, calibrated_evaluator_consensus, or null",
    "code_revision": "git sha",
    "content_hash": "sha256",
    "pii_status": "not_scanned",
    "retention_class": "research"
  }
}
```

## Operational tables

Use PostgreSQL for metadata and structured records:

- `conversations`: conversation ownership and lifecycle metadata.
- `messages`: ordered user, system, assistant, and local-tool messages.
- `interactions`: one generation request and its current workflow state.
- `interaction_failures`: immutable tokenization and generation failures that
  cannot truthfully populate a successful interaction record.
- `generations`: model outputs and decoding parameters.
- `model_versions`: base weights, adapters, quantization, and runtime metadata.
- `tokenizer_versions`: tokenizer revisions and chat-template hashes.
- `token_measurements`: counts by component and counting method.
- `context_documents`: immutable references to supplied evidence.
- `claims`: atomic claim spans extracted from responses.
- `evidence_links`: claim-to-evidence relationships and evidence spans.
- `evaluator_runs`: evaluator inputs, model versions, raw results, and status.
- `evaluation_dimensions`: individual rubric scores and confidence.
- `human_annotations`: independent labels, annotator role, and adjudication.
- `dataset_versions`: immutable manifests, sources, filters, and split policy.
- `dataset_members`: record membership and training eligibility.
- `training_runs`: data, code, parameters, metrics, and output artifacts.
- `deployment_events`: local candidate activation and rollback history.

Failed attempts retain their client request ID, submitted messages, generation
parameters, model identity, failure stage, exception type, local error
message, code version, and timestamp. They intentionally omit generated output
and token counts. A retry with the same request ID must reproduce the stored
failure rather than silently running the model a second time.

Large raw prompts, model payloads, corpora, JSONL/Parquet exports, checkpoints,
and reports should live in a local content-addressed artifact directory. The
database stores their paths, hashes, media types, sizes, and retention state.

## Training eligibility

- `gold_eligible`: human-adjudicated, evidence-backed example.
- `silver_eligible`: calibrated automated consensus above a fixed threshold.
- `analysis_only`: useful for research but not training.
- `quarantined`: uncertain, disputed, unverified, or out of distribution.
- `rejected`: corrupted, duplicated, policy-invalid, or contaminated.

A gold record must reference the SHA-256 hash of a human-adjudication artifact.
A silver record must reference the SHA-256 hash of a calibrated evaluator
consensus artifact. The referenced hash must occur in the approved M2 evidence
package. Other eligibility states cannot carry a training qualification.

Eligibility changes must be stored as events with the responsible rule or
reviewer and must never destroy the original labels.

## Schema validation

- Validate exports with Pydantic and generated JSON Schema.
- Use database constraints for enum states, uniqueness, and foreign keys.
- Test schema migrations on a restored database copy.
- Test JSONL and Parquet round trips.
- Verify artifact checksums during every dataset build.
- Rebuild the same dataset version twice and require identical manifests.
