# Detecting incomplete rewrites

## Exploratory analysis plan

On 15 December 2026 UTC, after seeing the first Dictation Cleanup and Transfer reports, we found fluent outputs that ended normally but retained only the end of the message. The full primary scores remain in the report. These two suites are now diagnostic. No Kanso or AASR model prediction has been used to design the following check.

A [two-stage grammatical correction study](https://aclanthology.org/2022.emnlp-main.785/) ranks edits after generation. Earlier work measures [overcorrection in automatic post-editing](https://aclanthology.org/W19-5416/). We ask a narrower question. Can a small classifier detect when an editor loses a continuous span of a dictated message?

1. Freeze the two-pass editor, its routing policy, instructions and decoding. Keep all eight editor runs in the training record, counting both executions of the expanded corpus.
2. Fit a separate binary logistic model on the 7,550 training pairs and deterministic synthetic damage to their nonempty references. Derive both the accepted and the corrupted examples from training data only. Simulate a missing beginning, middle, end, or replacement of a contiguous span by neighboring material. Use targets of at least eight words for corruption, with a removed span between one eighth and three quarters of the words. Keep short valid rewrites as positives. Use word alignment, lengths, counts and disjoint vocabulary, with no learned word identity. Standardize on training only, balance classes equally and penalize squared coefficients with strength 0.001.
3. Choose the cutoff once on the 464 original development cases. Among nonempty true edits use the order statistic at rank `ceil(0.99 (n + 1))`, in ascending order of estimated damage. This follows a [finite-sample quantile convention](https://arxiv.org/abs/2107.07511). Development families and examples are dependent, the fold has already informed design, and artificial damage differs from model errors. There is no claimed statistical coverage guarantee.
4. When a proposed edit exceeds the cutoff, return the exact source and mark it for review. Keep existing abstentions and copies. Test this same decision after routed output and after ungated generation. Measure exact edits, exact clean copies, word-loss warnings, the number of missing tokens, and the fraction of good development edits rejected. Report the cost of false alarms and any losses of exact corrections. Do not tune on test labels.
5. For a separate unseen comparison, run the fixed rule on the first Kanso and AASR replays. Keep official-prompt diagnostics separate from the native prompt. Do not call a reanalysis of the two exposed suites an independent gain. A lexical test can detect damage without knowing which proposition the speaker intended. A flagged message may be a legitimate rewrite.

## Reproduce the check

From the root of the repository, rebuild the [expanded data](../extension). Use Python 3.12 with NumPy. The script rejects other data or an overlap of IDs. Small numerical differences in floating-point optimization can change the final bytes. The published [fit summary](../../../research/fonlume4/results/verification-training.json) pins the trained artifact.

```sh
lab=lab/fonlume4
work=.local/v4
uv run --no-project --python 3.12 --with numpy python "$lab/preservation/fit.py" \
  --records "$work/extension" --out "$work/guard"
uv run --no-project --python 3.12 --with numpy python -m unittest discover -s "$lab/preservation"
```

Run the [evaluation preparation](../evaluation) first. A prediction file contains exactly one JSON object per input, with the original ID and a string output. Replace the sample locations below with the prediction and output locations for your run.

```sh
python3 "$lab/preservation/apply.py" dc "$work/guard/omissions.json" \
  "$work/results/extended/dc.pred" "$work/guard/dc.pred"
```

The model uses a normalized Unicode tokenizer for features. Its decision is independent of the external scorer, which uses a different word definition. An empty suppression made by the routing head is distinct from a generated draft. The demo checks nonempty generated edits only. Offline scoring applies the verifier to completed output strings. No suppression or empty output changed in the published Dictation Cleanup or Transfer replays.

## What changed

The training set yielded 7,530 valid messages and 26,896 simulated failures. At rank 254 of 255, the development cutoff was 0.8974639. The verifier flagged one genuine edit and 789 of 1,596 simulated failures. Detection was weakest on middle deletions (121/399) and strongest on overwrites (281/399).

On the 374 English cases it returned eleven original inputs, recovered one clean message and lost two exact corrections. The total number of missing word occurrences fell from 2,229 to 290. It changed no routed outputs in 144 short bilingual examples. These are post-hoc results. The [failure analysis](../diagnostics) and the [complete paired report](../../../research/fonlume4/results/dictation-cleanup.json) retain the unmodified system for comparison.
