# How far is each draft from the reference?

The frozen FonLume 4 editor with its omission check required fewer single-character changes than C4 on 117 English messages, more on 52 and the same number on 205. The total fell from 8,933 to 3,297. This advantage survives removing any one message or any one of the 44 benchmark personas. The comparison with the published flow-ft outputs is much more sensitive to one case.

This is a secondary analysis performed after the original [Dictation Cleanup](https://github.com/AbhishekBarali/dictation-cleanup-dataset/tree/a587a62960bc40b24c717c2524d03062c9208ffa) replay. The underlying outputs are unchanged. Model developers had seen the failures before fitting the omission check. No new text was generated for this analysis.

## Reference distance

For each message, count the minimum number of single-character insertions, deletions and substitutions required to make the prediction match its reference. Characters are Unicode code points. Keep spelling, case, whitespace and punctuation. Divide the total by all 329,565 reference characters for a pooled character error rate (CER). An empty reference contributes no characters to the denominator. A spurious output on such a case still counts. Typing effort, semantic accuracy and human preference require separate measurements.

| System | Total operations | CER ↓ | 95th percentile per message | More than 100 operations | Largest |
|---|---:|---:|---:|---:|---:|
| Copy | 6,404 | 1.943% | 91.00 | 15 | 415 |
| C4 | 8,933 | 2.711% | 104.50 | 20 | 2,464 |
| Always generate | 22,125 | 6.713% | 139.15 | 20 | 3,943 |
| Routed | 13,007 | 3.947% | 72.85 | 13 | 3,943 |
| Routed with check | 3,297 | 1.000% | 65.35 | 5 | 207 |
| flow-ft | 37,898 | 11.499% | 19.00 | 3 | 36,275 |

The checked system improved over C4 by 1.710 percentage points. A paired bootstrap over 44 personas gives a 95% interval for the signed change of [−3.525, −0.629] points. Dropping one persona at a time gives a range of [−1.781, −0.985]. Only 5 of the checked results needed more than 100 operations, compared with 20 for C4. These are post-hoc differences, with no correction for testing multiple outcomes.

## Why the total is not a ranking

One externally supplied prediction contained 37,745 characters for a 1,483-character reference. It accounted for 36,275 of the 37,898 operations attributed to flow-ft. The cause is unknown. We kept it in the main comparison. Removing this same example from both systems reverses the ordering, leaving 1,623 operations for flow-ft and 3,297 for the checked editor. The external system also had fewer errors at the 95th percentile. Across the 374 pairs, the checked editor was closer on 41, farther on 90 and tied on 243.

On the **190 inputs that really needed an edit**, C4 used 3,884 operations (2.352%), checked FonLume 4 used 2,707 (1.639%) and flow-ft used 1,161 (0.703%). The difference for FonLume 4 versus flow-ft was +0.936 points with a paired 95% interval of [+0.480, +1.453]. This subset contains 165,171 reference characters. The extreme flow-ft result belongs to the clean subset. The weaker result on needed edits agrees with fewer exact corrections in the main study.

## Reproduction

[Aggregate JSON](../../../research/fonlume4/results/character-distance.json) · [Paired scores and prediction hashes](../../../research/fonlume4/results/dictation-cleanup.json) · [Source](distance.py)

The script checks the original prediction hashes, ID coverage and exact-match totals before computing distances. It draws 10,000 samples of entire personas with replacement, using the same draw for every system and seed 20261214. It recomputes both numerator and denominator on each draw. Percentile intervals use linear interpolation. The leave-one-out ranges cover every common message removal and every common persona removal. The final sensitivity analysis removes the message with largest absolute paired distance difference from both sides.

With the private prediction files and the [prepared public test](../evaluation), run from the repository root. Set the four paths below to the byte-identical archived predictions. A retrained model will generally produce different hashes.

```sh
python3 lab/fonlume4/diagnostics/distance.py \
  --c4 "$C4_PRED" --direct "$DIRECT_PRED" \
  --routed "$ROUTED_PRED" --checked "$CHECKED_PRED" \
  --out .local/v4/distance-check.json
cmp .local/v4/distance-check.json research/fonlume4/results/character-distance.json
```

The reference environment used Python 3.12, NumPy 2.5.5 and RapidFuzz 3.14.7. No audio, text, predictions, IDs or persona labels are exported.
