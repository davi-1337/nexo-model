# S1b. Which decoder change costs words?

Development-only follow-up frozen on 2026-12-13, after S1. The 200 held-out S1 readings have already been scored. This experiment never uses them for model selection or measurement. Evaluate only the original 24+24 development utterances used to select the first adapter. Do not deploy or relabel the original result.

The 256-step adapter added 50 Portuguese and 11 English word edits on development speech. In Portuguese 11 fewer deletions came with 18 additional insertions and 43 extra substitutions. One output contained a non-Latin letter. All four Portuguese development readers regressed. A correction to a local decoding error cannot explain that pattern alone.

One testable possibility is that the update changed how the decoder predicts words from earlier tokens more than this dataset supports. Other plausible causes include the transcription conventions, rare literary vocabulary and the choice of recordings. [Bagat et al., Interspeech 2025](https://www.isca-archive.org/interspeech_2025/bagat25_interspeech.html) study forgetting with accented English and specialized adapters. [Qian et al., Interspeech 2024](https://www.isca-archive.org/interspeech_2024/qian24_interspeech.html) evaluate retention while adding a language. Neither result predicts the effect in our setting.

## Controls and decision

1. Reload S1 at step 256. Set the self-attention contribution to zero and leave the acoustic cross-attention contribution alone. Reverse the intervention. Also scale both by 0.25. These are inference changes to jointly learned weights.
2. Train the same 256 steps at one fifth of the original learning rate, 0.0001. Compare all original adapters to cross-attention-only training at that rate. Keep their initialization, batches and every other setting fixed. The latter experiment tests retraining under a constraint, a different question from switching tensors off after learning.
3. Compare corpus word and character edits by language against Tiny, preserving raw predictions. A useful direction must recover both languages to within 0.5 percentage points WER of Tiny and improve at least one by 1 point with no increase in CER on either. If no arm passes, retire decoder-only changes on these references. If one passes, investigate with new readers and a new seed before further claims. This screen carries selection bias.
4. Local MLX only. Budget two minutes, under 4 GiB, no rented cost. Stop on frozen-weight mismatch, nonfinite loss or a selection mismatch. Save adapter hashes and training traces separately from S1. Retain the original S1 artifacts and model choice unmodified.
