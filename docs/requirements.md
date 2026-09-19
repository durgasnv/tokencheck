# Project requirements

## Core objective

Build a local machine-learning system that evaluates and improves model
responses through pre-training research, post-training, automated
model-generated feedback, hallucination detection, and token-level analysis.

Each interaction should capture at least:

- Model name and immutable model revision.
- Tokenizer name, revision, and chat-template revision.
- User prompt and all other messages supplied to the model.
- Retrieved context or reference information.
- Input, output, and total token counts.
- Model-generated response.
- Automated evaluator feedback.
- Claim-level and response-level hallucination predictions.
- Quality and correctness scores.
- Generation, evaluation, and training provenance.
- Relevant latency, hardware, decoding, and experiment metadata.

## Processing workflow

For each new input, the system should:

1. Receive the input through a local CLI, batch file, or in-process call.
2. Generate a response with a local target model.
3. Calculate input tokens with the target model's tokenizer and actual chat
   template.
4. Calculate output tokens with the same tokenizer.
5. Pass the prompt, response, context, and references to local evaluation
   components.
6. Generate structured automated feedback.
7. Predict claim-level and response-level hallucination probabilities.
8. Produce an evaluation signal, confidence, and training-eligibility state.
9. Store the complete interaction and evaluation with immutable provenance.
10. Build versioned post-training datasets only from validated interactions.

## Automated feedback

User feedback must not be required for the core training loop. Feedback should
be produced by one or more local evaluator models and deterministic scorers.

The evaluator should assess:

- Factual support against supplied evidence or approved reference corpora.
- Correctness.
- Relevance.
- Completeness.
- Instruction following.
- Quality and style.
- Hallucination probability.
- A concise explanation and, when possible, a corrected response.

Model-generated feedback is not ground truth. The system must investigate and
measure:

- Evaluator-to-human agreement.
- Evaluator calibration and stability.
- Position, verbosity, family, and self-preference biases.
- Evaluator hallucinations and unsupported explanations.
- Disagreement among evaluators.
- Confidence and abstention thresholds.
- Filtering of incorrect or uncertain feedback.
- Feedback-loop and reward-hacking risks.

Generation, evaluation, hallucination detection, and training should be
separate, replaceable components. The project should compare single-evaluator,
multi-evaluator, reference-based, reference-free, and deterministic approaches.

## Hallucination definition

Hallucination must be evaluated at claim level where possible. Supported label
states are:

- `supported`: justified by the available evidence.
- `contradicted`: conflicts with the available evidence.
- `not_enough_information`: cannot be verified from available evidence.
- `non_factual`: does not make an externally verifiable factual claim.
- `mixed`: response-level label for responses containing multiple states.

The system must distinguish:

- Groundedness relative to supplied context.
- World factuality relative to authoritative sources.
- Task correctness.
- Quality dimensions unrelated to factual claims.

Lack of evidence must not automatically be converted into a falsehood label.

## Token analysis

For every interaction, calculate and retain:

- Raw user-text tokens.
- System-message tokens.
- Conversation-history tokens.
- Context and local tool-description tokens.
- Fully serialized model-input tokens.
- Visible output tokens.
- Total tokens.
- Special-token count.
- Character and byte lengths.
- Tokenizer name and immutable revision.
- Tokenization method and library version.
- Chat-template content hash.
- Truncation and context-window metadata.
- Tokens per second and, where locally available, token log probabilities.

Token usage should be analyzed against prompt complexity, response length,
task, model behavior, hallucination probability, evaluation scores, feedback,
decoding settings, and model version.

Each model must use its own tokenizer. Counting visible strings without the
model's actual chat template is not considered an exact input count.

## Training and post-training

The research must separate:

- Foundation pre-training from scratch, which is outside the minimum viable
  system unless substantial compute and licensed data become available.
- Continued or domain-adaptive pre-training on approved local corpora.
- Supervised fine-tuning on verified demonstrations and corrections.
- Preference optimization on validated chosen/rejected pairs.
- Reward-model research.

The initial practical sequence is baseline evaluation, optional domain-adaptive
pre-training, supervised fine-tuning, and then offline preference optimization.
Online reinforcement learning is deferred until reward reliability and
reward-hacking controls have been demonstrated.

## Dataset generation

The initial dataset should combine:

- Existing hallucination and fact-verification datasets.
- Existing instruction-following and question-answering datasets.
- Reference-grounded examples.
- Locally generated prompts and multiple candidate responses.
- Controlled synthetic hallucinations.
- Automatically generated evaluator feedback.
- A stratified, human-verified calibration and test subset.

All sources require provenance, license review, deduplication, contamination
checking, and source-aware train/validation/test splitting.

## No-API constraint

APIs must not be used. For this project, that means:

- No hosted inference, embedding, evaluation, tokenizer, or training APIs.
- No HTTP or web API as the product interface.
- No dependency on remote services during normal generation, evaluation,
  training, or inference.
- No automatic dataset or model downloads at runtime.
- Models and datasets may be imported manually during an explicit setup step,
  after license and checksum verification.
- Runtime component boundaries use Python protocols/classes, CLI commands,
  local job records, and files rather than network endpoints.

Local database drivers and in-process library interfaces are allowed; “API” in
this constraint refers to hosted/network APIs and an HTTP application API, not
ordinary internal programming interfaces.

## Git rules

- Use single-line conventional commits.
- Keep commits focused and logically separated.
- Explain what changed and why before each commit.
- Do not add the user as a collaborator or co-author.
- Never push automatically or without explicit instruction.
