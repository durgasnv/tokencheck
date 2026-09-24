# Supervised fine-tuning and completion-only loss

## What supervised fine-tuning means

Supervised fine-tuning, usually shortened to **SFT**, continues training a
pretrained language model on examples of desired behavior. Each example tells
the model, “for this input, produce an answer like this output.”

TokenCheck represents an SFT example as:

```json
{
  "prompt": [{"role": "user", "content": "What is 2 + 2?"}],
  "completion": [{"role": "assistant", "content": "2 + 2 equals 4."}]
}
```

The prompt provides the condition. The completion provides the training target.
The example may enter training only after its provenance and qualification have
passed the project gates.

## From text to training tokens

The model does not train directly on words. Its model-specific tokenizer turns
the rendered conversation into integer token IDs. The chat template adds role
markers and control tokens expected by that model.

For every position, a causal language model predicts the next token. During
training, the prediction is compared with the expected token. A wrong,
confident prediction receives a larger penalty than a correct prediction.

## Cross-entropy loss

The usual training objective is token-level **cross-entropy loss**. For a target
token with model probability `p`, its contribution is:

```text
loss = -log(p)
```

The trainer averages this value over the tokens included in the loss. Gradient
descent then changes trainable parameters in a direction expected to reduce the
loss on later steps.

A lower training loss means the model is fitting the training tokens better. It
does not prove that answers are more factual, relevant, safe, or useful.

## Why completion-only loss matters

A conversational record contains both user and assistant text. If every token
is used as a target, the model is also rewarded for reproducing user prompts.
That is normally not the intended instruction-tuning objective.

**Completion-only loss** masks the prompt tokens. Masked positions usually
receive a label such as `-100`, which tells the loss function to ignore them.
Only the approved assistant completion contributes to the optimization loss.

TokenCheck therefore exports separate conversational `prompt` and `completion`
fields and explicitly enables completion-only loss in its local SFT runner.

## Important training terms

**Epoch:** One pass through the complete training dataset.

**Batch:** A group of examples processed together for one forward and backward
calculation.

**Gradient:** A set of values describing how each trainable parameter should
change to reduce loss.

**Learning rate:** The scale of each parameter update. Too high can make
training unstable; too low can make learning extremely slow.

**Gradient accumulation:** Combining gradients from several small batches
before updating parameters. This approximates a larger batch when memory is
limited.

**Sequence length:** The maximum token length processed for one example. Memory
use rises rapidly as this value increases.

**Checkpoint:** Model or adapter state saved during or after training.

## Overfitting and memorization

**Overfitting** occurs when a model learns the training examples but fails to
generalize to new inputs. Warning signs include falling training loss while
validation quality stops improving, excessive copying, or worse performance on
protected evaluation slices.

Controls include:

- Keeping validation and test records out of training.
- Deduplicating and checking contamination before splitting.
- Limiting epochs and monitoring validation behavior.
- Evaluating exact memorization and near-copying.
- Comparing multiple random seeds when practical.

## What to evaluate after SFT

Evaluate the candidate and original model on the same frozen suite. At minimum,
compare:

- Correctness and factual support.
- Claim-level hallucination behavior.
- Relevance, completeness, and instruction following.
- Calibration and appropriate uncertainty.
- Output-token usage and verbosity.
- Latency and memory use.
- Performance by task, language, domain, risk, and response length.

Only a successful training command is an engineering result. Model improvement
requires statistically supported evaluation and an approved promotion gate.
