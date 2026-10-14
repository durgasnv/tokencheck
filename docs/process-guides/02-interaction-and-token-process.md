# Interaction generation and token-counting process

## Purpose

This process creates a model response and stores enough information to reproduce
and inspect it. Token measurement occurs with the same tokenizer and serialized
prompt used by generation.

## Inputs

- Ordered system, user, assistant, and local-tool messages.
- An immutable model identity and tokenizer identity.
- Temperature, top-p, maximum output tokens, and seed.
- A client request ID used for idempotency.

**Idempotency** means retrying the same request ID with the same data returns the
existing interaction instead of creating a duplicate. Reusing that ID with
different data is rejected.

## Process

1. Validate that at least one user message exists.
2. Resolve the local model and its exact tokenizer.
3. Apply the model's chat template to every message.
4. Convert the serialized prompt into token IDs.
5. Reject an input that exceeds the configured context window.
6. Generate the response locally.
7. Record the exact input token IDs consumed and output token IDs produced.
8. Calculate component, total, character, byte, and special-token counts.
9. Store prompt and response artifacts under SHA-256 content hashes.
10. Store the normalized interaction in the append-only SQLite ledger.

If chat-template tokenization or local generation fails, the orchestrator stores
a separate failed-attempt record containing the request ID, messages, model,
parameters, failure stage, exception type, and error message. Failed attempts do
not invent generation or token measurements that were never produced.

Retrying the same request ID and input returns the recorded failure without
executing the model again. Reusing that request ID with different input,
parameters, or a different model is rejected. Recovery therefore requires an
operator to diagnose the original failure and submit a deliberately new request
ID after correcting its cause.

## Token measurements

`user_text_tokens` counts the latest visible user content. `system_tokens` and
`history_tokens` describe system instructions and earlier conversational
content. `context_tokens` counts content carried in explicit local-tool
messages, such as retrieved evidence. Context embedded directly in a user or
system message remains part of that message's count because the tokenizer
cannot safely infer which text is evidence.

These component counts are useful for analysis but may not sum to
`serialized_input_tokens` because the serialized input also contains special
tokens and template formatting.

`total_tokens` is always:

```text
serialized_input_tokens + output_tokens
```

`tokens_per_second` measures output-token throughput during generation:

```text
output_tokens / (generation_latency_ms / 1000)
```

It excludes model-loading and prompt-tokenization time. The measurement should
therefore be compared only between runs whose model-loading and timing scope are
equivalent.

The tokenizer name, revision, implementation version, and chat-template hash
are stored with each measurement. Token counts from different tokenizers must
not be compared as though token boundaries were identical.

## Current implementation

The bundled byte tokenizer assigns one token per UTF-8 byte plus explicit role
and boundary tokens. The `echo` generator consumes those exact IDs, making it a
deterministic integration fixture.

The optional Hugging Face adapter accepts only a local directory, sets
`local_files_only=True`, rejects remote model code, and uses the checkpoint's
chat template. A real checkpoint requires manually installed local
Transformers/PyTorch dependencies and manually provisioned weights.

## Commands

```bash
PYTHONPATH=src python -m tokencheck doctor
PYTHONPATH=src python -m tokencheck tokens inspect --prompt "Hello"
PYTHONPATH=src python -m tokencheck interact \
  --prompt "Hello" --request-id example-001
PYTHONPATH=src python -m tokencheck generate \
  --input examples/prompts.jsonl --output var/generated.jsonl
PYTHONPATH=src python -m tokencheck show <interaction-id>
```

## Validation

- Confirm recorded counts equal actual unpadded model input/output ID lengths.
- Test Unicode, emoji, multilingual text, empty content, multi-turn messages,
  context limits, and output limits.
- Pin model weights, tokenizer files, template, runtime, and quantization.
- Never claim exact counts for a model when using a different tokenizer.

## Common failures

- Counting visible text without role/control tokens.
- Adding special tokens twice.
- Changing a chat template without changing its stored hash.
- Comparing byte length, character length, and token length as equivalent.
- Silently truncating context.
- Retrying a failed request under the same ID and expecting the model to run
  again.
- Treating missing token measurements on a failed attempt as zero-token model
  output.
- Raising exceptions that contain secrets: exception messages are stored
  verbatim in the local failure ledger and must not include credentials.
