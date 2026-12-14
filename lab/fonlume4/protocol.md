# FonLume 4 evaluation plan

Frozen on 2026-12-14 before new training. This is an internal analysis plan. The public tasks have been used before. Evaluation sets are excluded from fitting and checkpoint selection.

## Text

Start from the unadapted Nanbeige4.3-3B weights. Test whether an explicit choice between keeping the source verbatim, editing a message, and returning an empty draft can reduce unnecessary rewrites. Optimize local changes with extra weight near differences. Use an independent development split to select the weights before viewing test results. Contrast with a matched direct rewrite, the earlier C4 deployment and a copy-only control. Where feasible, also remove the decision at inference to isolate copying effects.

Use the original scorer on all 374 published Dictation Cleanup inputs. The two primary counts are exact edits out of 190 and unmodified clean inputs out of 184. Compare paired outcomes and resample at the persona level. Aim to make at least ten more exact corrections than C4 without losing clean copies or increasing the 65 word-loss warnings. The stronger published flow-ft comparison requires matching or exceeding its 90 corrections, 164 clean copies and at most 36 warnings. Inspect formatting, retractions and word loss. Do not infer a ranking from a composite of our own design. Report a new external Kanso replay and independent bilingual test as transfer diagnostics, with separate protocols. All systems keep their native instructions unless labeled otherwise.

## Voice

Test whether training more cross-attention projections under simulated acoustic variation improves recognition over a frozen Cohere Transcribe 2 base. Select on development only. Report word edits divided by reference words, not a mean over utterances. Compare the public FLEURS Portuguese and English test recordings in their original form and under deterministic 12 dB noise. Retain the existing casefolded word normalization with digits and accents. The target is at least 0.05 percentage points lower macro WER in noise, with no more than 0.05 points of clean degradation per language. Test both languages separately. Resample paired sentence IDs, not individual readings of the same phrase. Use a matched clean-only training control if feasible.

On Apple Silicon, evaluate expanded conversation material locally without uploading audio, predictions or references. Include the entire first NURC-SP shard of Tarsila-ASR and validation shard 5 of EdAcc. Separate the previously inspected first 100 NURC-SP clips and EdAcc conversation C55 from new material. Preserve case-independent words with diacritics and digits. Account for nonlexical annotations and for missing speaker or session identifiers in uncertainty estimates. These are diagnostic slices. Do not treat them as official corpus scores.

## Decision

Publish experimental adapters and their limitations with immutable revisions as authorized. A package can be useful for comparison even when it fails the improvement criteria. Leave the current application intact. Report cold setup separately from warm inference. No claim of worldwide leadership without a matched independent comparison. All data for the rented job must be cleared for processing there. Keep private evaluation and credentials off the instance.

## Implementation lock

This section fixes development choices after inspecting the training data and before any FonLume 4 optimization. Run full matrix updates for K and V in the last twelve physical blocks and compare with rank-eight updates on the same blocks. Both start at zero added weight and have a shared three-class head. Select the minimum development training objective at one half, one, two or three passes. Use the same objective to compare ranks. Each example has equal weight before the clean-copy discount. The router is trained on the last prompt state. Test both the routed and direct decoders. The direct decoder uses the same jointly learned weights, so it tests the inference decision only. A generation reaching the cap returns the input.

For voice, fit full matrix Q and V updates in all eight cross-attention blocks. Use aligned clean and corrupted views and contrast them with training on clean audio only. Average per recording before averaging over each balanced minibatch. Select the minimum equally weighted development WER across PT, EN, clean and noisy conditions at the same four checkpoints as above. Break ties in favor of the earlier snapshot. Use the noisy student for the primary robustness comparison. Report the clean control even if it wins. Record any deviations and later exploratory analyses separately.
