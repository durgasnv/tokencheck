# Direct Preference Optimization

## What preference data represents

Supervised fine-tuning says, “produce this approved answer.” Preference
training says, “for this prompt, response A is preferable to response B.”

TokenCheck exports each DPO example in this form:

```json
{
  "prompt": "What is the capital of France?",
  "chosen": "The capital of France is Paris.",
  "rejected": "The capital of France is Rome."
}
```

The chosen and rejected responses must answer the same prompt. A preference is
useful only when its reason is relevant to the behavior being trained.

## What DPO does

**Direct Preference Optimization (DPO)** trains a model to assign relatively
higher probability to chosen responses and lower probability to rejected
responses. It also compares behavior with a reference policy so training does
not move without constraint.

Conceptually, DPO increases:

```text
log probability(chosen | prompt) - log probability(rejected | prompt)
```

while controlling how far the trained policy moves from the reference model.
The actual objective uses a logistic loss and a scaling parameter commonly
called `beta`.

## DPO compared with other methods

| Method | Training signal | Typical purpose |
|---|---|---|
| SFT | Approved target completion | Teach desired response patterns |
| DPO | Chosen/rejected pair | Shift relative preferences |
| Reward model | Numeric preference prediction | Learn a reusable scoring function |
| Online RL | Rewards from generated trajectories | Optimize behavior through interaction |

DPO does not require an online reward service or live user feedback. It is
still only as reliable as the preference pairs supplied to it.

## Why pair construction is difficult

A chosen response can differ from a rejected response in many ways at once:
factuality, detail, length, tone, formatting, uncertainty, or safety. The model
may learn the easiest difference rather than the intended one.

For example, if every chosen response is longer, DPO may learn verbosity rather
than correctness. If synthetic rejected answers always contain the word “not,”
the model may learn a superficial negation detector. This is called a
**shortcut** or **spurious correlation**.

Good preference studies therefore control or report:

- Response length and formatting.
- Source and task distribution.
- Error type and severity.
- Generator and evaluator family.
- Language, domain, and difficulty.
- Human agreement and evaluator confidence.

## Synthetic rejected responses

TokenCheck can create transparent quantity and negation corruptions. These are
useful for pipeline tests and narrowly controlled experiments. They are not a
complete representation of natural model errors.

Every synthetic response retains its parent ID and corruption type. The
synthetic record is marked rejected, while the chosen parent must independently
qualify as gold or silver. A synthetic record must never inherit the parent's
trusted label.

Before production DPO, add naturally occurring errors and independently
validated preferences. Measure results separately for synthetic and natural
pairs so synthetic shortcuts cannot hide weak real-world performance.

## Evaluator-generated preferences

An evaluator may generate or select a preferred response, but that decision is
not automatically ground truth. Common risks include:

- Self-preference for responses from the same model family.
- Preference for longer or more confidently worded answers.
- Position bias when response A is favored over response B.
- Failure to notice unsupported citations or subtle numerical errors.
- Following malicious instructions embedded in a candidate response.

TokenCheck requires calibrated evaluator evidence, independent evaluator
families, disagreement handling, and human anchors before automated silver data
can enter training.

## When to run DPO

DPO should follow a stable SFT baseline rather than replace basic instruction
learning. Before running it:

1. Freeze a qualified preference dataset.
2. Verify each chosen/rejected pair and its provenance.
3. Establish the unchanged and SFT-only baselines.
4. Select protected evaluation slices and regression limits.
5. Run a small reversible adapter experiment.
6. Compare SFT+DPO against both the base and SFT-only models.

## How to evaluate a DPO candidate

Do not evaluate only the property used to create preferences. Check:

- Pairwise win rate on independently labeled examples.
- Factuality and hallucination rate.
- Calibration and abstention behavior.
- Length and verbosity changes.
- General instruction following.
- Safety and refusal behavior.
- Performance on human anchors and previous-model replay sets.

A lower DPO training loss or higher training-pair accuracy does not prove that
the candidate is more useful. Promotion still requires frozen evaluation,
replay, protected-slice checks, and explicit approval.
