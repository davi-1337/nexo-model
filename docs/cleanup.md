# DizFIO C · English dictation experiment

B left the required changes in an external dictation test untouched. I wanted to know whether choosing among small, explicitly typed edits could help without turning command words in ordinary sentences into formatting. C is a separate Python experiment. It has no link to the clipboard, Nexo runtime or B's classifiers.

## Reproduce

Use the [locked environment](../README.md). Only the first download needs a connection.

```sh
mkdir -p .local/c
curl -fL https://raw.githubusercontent.com/AbhishekBarali/dictation-cleanup-dataset/a587a62960bc40b24c717c2524d03062c9208ffa/train-3337.jsonl -o .local/c/train-3337.jsonl
uv run --locked --offline python cleanup.py train
uv run --locked --offline python -m unittest test_cleanup
echo '"Please use snake case batch size and save it."' | uv run --locked --offline python cleanup.py infer
```

My run returned “Please use batch_size and save it.” Use `all` instead of `infer` to bypass the classifier and take the first proposed edit. The CLI reads one JSON string per line. Review is always false. **Do not use the output for automatic insertion.** The model can remove meaningful repetition, discard punctuation or misread the end of a spoken identifier.

The training source is [Dictation Cleanup Dataset](https://github.com/AbhishekBarali/dictation-cleanup-dataset/tree/a587a62960bc40b24c717c2524d03062c9208ffa), copyright 2026 Abhishek Barali, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I partitioned the training pairs, generated edit candidates and derived binary training labels. Neither those rows nor the fitted coefficients ship here. The script checks the training SHA-256 and the exact coefficient digest before inference.

## Training and validation

I reserved every fifth numbered persona for validation and excluded matching normalized inputs from training. This left 2,714 training messages and 623 for validation. The independent upstream test was reserved for a separate evaluator. The training loop receives no test file.

For each message, C proposes edits for line breaks, identifier case, repeated spans, a short symbol vocabulary or punctuation noise. Each candidate must match the entire reference to receive a positive label. A regularized logistic regression uses cue, punctuation, casing, boundary and neighboring word features observed at least three times. The final model used 146 coefficients and 565 candidate examples, including 192 positives. It picks the highest score at or above zero, otherwise copies the message.

| Validation method | Changed | Matched required edits | Clean texts damaged | Exact /623 | Mean distance |
|---|---:|---:|---:|---:|---:|
| Copy | 0 | 0 | 0 | 252 | 0.18846 |
| First proposal | 101 | 48 | 19 | 281 | 0.13848 |
| Learned gate | 37 | 26 | 3 | 275 | 0.14581 |

Distance divides character edits by reference length, with denominator at least one. An earlier version used 109 coefficients, kept the first eligible proposal and required a score of one. It repaired nine messages and damaged one. I tried seven thresholds on validation, added a sentence-capitalization alternative and changed ranking. These results therefore describe development. The final gate sacrificed some correct edits to preserve more clean messages. The deterministic control had higher exact agreement here.
