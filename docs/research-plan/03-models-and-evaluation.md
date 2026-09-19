# Part 3 — Models, evaluation, hallucination detection, and tokens

## 7. Baseline model

**Work:** Measure the unmodified target checkpoint and simple evaluators such as
lexical overlap and NLI entailment. Compare with a stronger local checkpoint if
hardware permits.

**Why:** Training and expensive judging must demonstrate value beyond untreated
generation and cheap deterministic methods.

**Data:** Frozen evaluation suite, model/tokenizer revisions, and hardware
profile.

**Output:** Quality, hallucination, calibration, latency, throughput, memory,
and token-use baselines.

**Tools:** Transformers, vLLM or llama.cpp, lm-evaluation-harness where
applicable, and custom groundedness tasks.

**Risks:** A weak baseline exaggerates gains; an impractically large baseline
does not represent the local system.

**Validation:** Use identical prompts, references, decoding controls, and metric
code; report slices and confidence intervals.

## 8. Target model

**Work:** Benchmark permissively licensed local instruct models near 1B, 4B,
and 8B. Qwen3-class models are an initial candidate rather than a requirement.
Select the smallest model meeting quality, language, context, and hardware
needs. Pin weights, tokenizer, template, adapter, quantization, runtime, and
generation settings.

**Why:** Model choice determines tokenizer behavior, training cost, latency,
licensing, and evaluator independence.

**Data:** Local hardware, domains, languages, context requirements, and license
policy.

**Output:** Model selection report and immutable local manifest.

**Tools:** Transformers/Accelerate for research; vLLM or llama.cpp for local
execution; safetensors for weights.

**Risks:** Template mismatch, quantization loss, insufficient context memory,
custom remote code, and missing token log probabilities.

**Validation:** Golden generations, long-context and truncation tests,
deterministic runs, and full-precision versus deployment-quantization tests.

## 9. Evaluator and feedback model

**Work:** Use local evaluators from model families different from the target.
Return structured scores, problems, evidence identifiers, correction,
confidence, and abstention reason. Hide target identity, randomize candidate
order, reverse pair order, require evidence for factual decisions, and retain
raw judge inputs/outputs.

**Why:** LLM judges exhibit position, verbosity, self-preference, reasoning, and
confidence biases. Their explanations may hallucinate.

**Data:** Human-scored examples, references, adversarial judge inputs, response
pairs, repeated judgments, and rubric variants.

**Output:** Versioned evaluator prompts, typed results, reliability reports, and
calibrated confidence.

**Tools:** Local constrained decoding, Transformers/vLLM, Pydantic, and
scikit-learn calibration.

**Risks:** Embedded prompt injection, evaluator/target correlation, invalid
structures, length preference, and false confidence.

**Validation:** Human agreement, order consistency, test/retest stability,
domain/length slices, fake citations, confident false answers, and
evaluator-directed instructions.

## 10. Hallucination detection methodology

**Work:** Combine atomic claim extraction, local evidence retrieval,
claim/evidence NLI, citation/entity/number checks, an independent local LLM
verifier, optional self-consistency, calibration, and response aggregation.

**Why:** Each method has distinct failure modes. Self-consistency can miss
repeated falsehoods, while retrieval/NLI can fail because evidence was missed.

**Data:** Claim spans, gold evidence, support/refutation/unknown labels, natural
hallucinations, synthetic errors, and no-evidence examples.

**Output:** Claim probabilities, evidence links, detector reasons, response
labels, confidence, and abstention.

**Tools:** spaCy or local claim model, FAISS, BM25, sentence-transformers, local
NLI, and numeric/entity checkers.

**Risks:** Retrieval false negatives, outdated evidence, bad claim boundaries,
multi-hop reasoning, and confusing unsupported with false.

**Validation:** Claim recall, evidence recall@k, claim macro F1, span F1,
response macro F1, PR-AUC, Brier score, expected calibration error, and
selective accuracy.

## 11. Token-counting methodology

**Work:** Load the exact tokenizer revision, render the actual chat template,
and count the resulting unpadded token IDs including special and generation
tokens. Record raw user, system, history, context, serialized input, output,
special tokens, characters, bytes, truncation, throughput, and optional local
log probabilities.

**Why:** Token vocabularies and control tokens vary by model. Counting visible
strings omits the actual serialized input.

**Data:** Messages, templates, special-token maps, tokenizer files, output token
IDs, truncation policy, and inference tensor shapes.

**Output:** Complete token records and golden fixtures per supported model.

**Tools:** Transformers `AutoTokenizer` and `apply_chat_template`, checksumed
tokenizer files, and local inference-engine token IDs.

**Risks:** Duplicate special tokens, template drift, Unicode cases, padding
mistakes, output-boundary ambiguity, and silent truncation.

**Validation:** Empty, multi-turn, Unicode, emoji, multilingual, local-tool,
maximum-context, and truncation tests. Counts must match actual unpadded tensor
lengths.

### Token research

Analyze token usage against task complexity, response length, model, version,
decoding, claim count, evaluator scores, and hallucination risk. Use Spearman
correlation for exploration and multivariate or mixed-effects models for
controlled analysis. Match or control response length and do not interpret
correlation as causation.
