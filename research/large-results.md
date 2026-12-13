# Fonlume 2 ASR-2.15B model card

On 13 December 2026 we tested two lightweight updates to [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/e317dfd3fbb332e2478a9d8f6672a5a73731ce6b). **Keep the 6-bit base for further local trials.** Both updates missed the [predeclared goal](large-protocol.md). The only held-out word gained by the A100 update was a change from a Roman numeral to the same number in words. The [instructions](../lab/large/README.md) let you hear it and compare all three transcripts.

## What was measured

All inference ran on the same Apple M4 Pro, 24 GiB, using [MLX Community's 6-bit conversion](https://huggingface.co/mlx-community/cohere-transcribe-2.0-6bit/tree/5084d9c8cb806833dbd92568fb333dfb12a4c49a). The original and conversion list [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). The conversion uses 64-value quantization groups. Its 2,095,739,688-byte weights have SHA-256 `dcf851bfeab9fdba574b3427e75620da818b1ad3d6f56a2392b1c75f98dc6ba1`. See the [full file hashes](../lab/large/assets.json). The [A100 adapter](https://huggingface.co/davia1337/Fonlume-2-ASR-2B/tree/6f8d0f166df6b1e8e1fbd915e3629a69b92cfae9) is public. The Mac adapter stays local. Preserve upstream attribution, notices and a description of modifications with any later distribution. No speech data or weights are bundled in the reports.

[Public readings](../lab/speech/DATA.md) supplied 128 training files per language, 59 minutes 7.61 seconds total. Neither external collection entered fitting or selection. Each run used the same ordered 256 IDs and 12,865 supervised tokens. We froze the pretrained model and added 131,072 FP32 parameters to the decoder. For each of its eight cross-attention blocks, we updated the query and value projections. The MLX weights have 192 packed 32-bit columns for 1,024 logical inputs. Each update multiplies the input by a 1,024 × 4 matrix and then by a 4 × 1,024 matrix. The residual multiplier is 8/4 times the requested strength. Both studies used Adam with learning rate 0.00015, maximum gradient norm 1, seed 315 and four recordings per step.

The Mac [pilot](../lab/large/results/pilot.json) gave the same initial loss with the adapter bypassed and enabled. Loss was 0.3284 on four training recordings, 6.9048 after reversing their audio and 0.00569 after twelve updates on the correct pairs. The next parameter update matched exactly after restoring the adapter and optimizer. The independent run then took 64 steps with a process restart at step 32. At every checkpoint 2,919 frozen MLX array identities were unchanged. This checks object replacement. The on-disk base also passed its digest check.

The [second fit](../lab/linux/cohere/README.md) used the original BF16 weights on an A100, then loaded the saved FP32 update on the same MLX base. Initialization, backend, quantization during training and Adam bias correction differ. These runs cannot isolate the effect of GPU or precision. The CUDA test inherited the Mac strength of 0.25 before its first evaluation. Full strength is shown only on development data. The cached S3 base hypotheses provide the identical-input control for CUDA. Its timings came from a separate pass.

## Accuracy

The model received 16 kHz mono audio with a known language, no feature dither and greedy verbatim decoding up to 112 output tokens. The score case-folds Unicode text in NFC, keeps word runs and joins with single spaces. Word error rate (WER) and character error rate (CER) divide total edit distances by total reference words and characters, respectively. CER includes normalized spaces. Digits, accents, abbreviations and words remain distinct. The test was full-file transcription. No editor, app integration or live streaming was evaluated.

| Development word edits | Words | Base | Mac 25% | Mac 100% | A100 25% | A100 100% |
|---|---:|---:|---:|---:|---:|---:|
| PT, 24 clips | 900 | 34 | 28 | 38 | 36 | 40 |
| EN, 24 clips | 535 | 4 | 4 | 6 | 4 | 5 |

The [Mac choice](../lab/large/results/choice.json) was locked before evaluating held-out readings. In a separate [language test](../lab/large/results/language.json) the base gave equal word and character edit counts with an unknown or correct language prompt. Three of 48 raw outputs differed. This supplies no evidence for requiring a language choice.

| Evaluation group | Words | Base edits | Mac 25% edits | A100 25% edits | WER in the same order | CER in the same order |
|---|---:|---:|---:|---:|---|---|
| PT readings, 100 clips | 3,095 | 98 | 105 | 97 | 3.166 / 3.393 / 3.134% | 1.100 / 1.210 / 1.077% |
| EN readings, 100 clips | 2,162 | 37 | 37 | 37 | 1.711 / 1.711 / 1.711% | 0.421 / 0.421 / 0.421% |
| NURC-SP, 100 clips | 1,915 | 132 | 130 | 132 | 6.893 / 6.789 / 6.893% | 4.577 / 4.633 / 4.633% |
| EdAcc, Brazilian speaker, 16 turns | 360 | 36 | 37 | 36 | 10.000 / 10.278 / 10.000% | 7.272 / 7.396 / 7.272% |
| EdAcc, partner, 16 turns | 279 | 22 | 22 | 22 | 7.885 / 7.885 / 7.885% | 6.129 / 6.129 / 6.129% |

The Mac update raised the two-language mean WER by 0.113 percentage points. The A100 update lowered it by 0.016 points. The threshold was a decrease of 0.25 points. No system returned an empty transcript on the 380 voiced inputs. On NURC-SP the Mac update reduced word edits by two but increased character errors from 489 to 495. The A100 update traded an insertion for a deletion and also made 495 character errors.

| Reading set | Substitutions / deletions / insertions, base | Mac 25% | A100 25% |
|---|---|---|---|
| PT | 74 / 13 / 11 | 75 / 19 / 11 | 73 / 13 / 11 |
| EN | 28 / 7 / 2 | 29 / 6 / 2 | 28 / 7 / 2 |

For the Mac update, PT improved on two readings and worsened on six. EN improved on three and worsened on three. Under paired resampling of readers with replacement, 10,000 draws gave 95% WER change intervals of +0.031 to +0.538 percentage points in PT and −0.302 to +0.278 in EN. For the A100 update they were −0.101 to 0 in PT and 0 to 0 in EN. Only four PT readers and 20 English readers contributed. Prior S1 and S2 comparisons already used these clips. Interpret these as regression measurements on this sample.

## What changed in the text

* On `5417_3702_000042`, the only A100 gain, “capítulo IX” became “capítulo nove”. The Mac version also changed the author's name from “Raul” to “rau”.
* On `5417_3702_000005`, the Mac update corrected “estátua de Deus” to “estátua de deusa”. On `5417_3702_000088`, it turned the reference “não o conhecia vi-o” into “não conhecia viu”. This accounts for three of the seven additional PT word edits.
* All three apparent English wins for the Mac update were surface forms. “tomorrow” became the reference's “to morrow”, “2 inch” became “two-inch” and “Mr.” became “mister”. It also turned “a roundel, lady” into “around, old lady”.
* Normalized scores hide formatting loss. Among 100 PT readings, 61 base outputs contained a comma, period, question mark or exclamation point. That count fell to 20 for the Mac update and 46 for A100. Capitalized starts fell from 88 to 58 and 85. At full strength the A100 version had zero such punctuation marks on 24 PT development clips. These [diagnostics](../lab/large/results/audit.json) measure frequency. The references do not establish correct punctuation. A future training test should pair corrections with preserved case and punctuation on an independent development set.

Both the original and Mac-updated model wrote “Yeah.” for 100 milliseconds of digital silence. An amplitude check suppressed it when the absolute peak was at most one 16-bit PCM unit. Both already returned empty for one second and five seconds of zeros, the low 120 Hz tone and seeded noise. The check blocked none of the measured voiced clips. This [limited diagnostic](../lab/large/results/silence.json) gives no assurance about real background noise. It was run on the base and Mac adapter only.

## Latency and cost

A wall-clock interruption occurred during the [first run](../lab/large/results/holdout.json). Its PT p95 was 764 ms for the base and 543 ms for the Mac update. EN p95 was 478 and 550 ms. We preserved the original timing trace. A [second run](../lab/large/results/replay.json) checked all 400 texts byte for byte and found no differences. It took 89.61 seconds by both wall and monotonic clocks. The table uses that run for readings and the original measurements for external clips and CUDA transfer. All timing figures cover warm decoding from a waveform in memory. RTF is total processing time divided by audio duration.

| Clips | Base p50 / p95 / p99 ms | Mac 25% ms | A100 25% ms | RTF, base / Mac / A100 |
|---|---|---|---|---|
| PT | 274 / 355 / 373 | 276 / 373 / 385 | 319 / 402 / 443 | 0.0183 / 0.0188 / 0.0215 |
| EN | 148 / 331 / 347 | 154 / 336 / 352 | 175 / 362 / 400 | 0.0217 / 0.0223 / 0.0256 |
| NURC-SP | 164 / 303 / 343 | 167 / 306 / 357 | 168 / 300 / 404 | 0.0248 / 0.0254 / 0.0256 |
| EdAcc, Brazilian | 163 / 327 / 332 | 168 / 339 / 339 | 149 / 296 / 305 | 0.0228 / 0.0235 / 0.0206 |
| EdAcc, partner | 139 / 279 / 336 | 142 / 284 / 329 | 124 / 250 / 290 | 0.0240 / 0.0244 / 0.0213 |

* The Mac [training log](../lab/large/results/latest.json) records 68.65 seconds of updates. Peak MLX allocation was 2.79 GB during training and 2.22 GB in the first held-out run. Peak process RSS in that evaluation was 2.57 GB. The local adapter is 528,012 bytes. No paid service was used for the Mac training or evaluation.
* The A100 run recorded 12.70 seconds in updates and 18.08 seconds in its training report, with 4.68 GB peak allocation. At the [nominal hourly rate](hardware-and-costs.md) of USD 1.09444, those 18.08 seconds correspond to about USD 0.0055. Actual hosting charges include other time, storage and transfers. The [local transfer run](../lab/large/results/cuda/run.json) took 106.54 seconds.

External checks reused row group zero of the [pinned Tarsila-ASR shard](https://huggingface.co/datasets/nilc-nlp/TARSILA-ASR/tree/2785788cf674adc35caf83c297942dab3592a1b8) for NURC-SP and one [EdAcc conversation](speech-transfer.md) in English. NURC-SP carries [CC BY-NC-ND 4.0](https://huggingface.co/datasets/nilc-nlp/CORAA-NURC-SP-Audio-Corpus). EdAcc carries [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We kept both outside fitting and published no conversation content. NURC-SP lacks a reliable reader key here. EdAcc covers one Brazilian speaker and a conversation partner, with common context and possible overlap. These local scores cannot establish average performance across accents or replace official benchmarks.
