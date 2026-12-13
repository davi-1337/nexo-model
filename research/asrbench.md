# What changes with Fonlume 2 ASR-2B?

**Keep the original 6-bit model as the default for comparison.** The public adapter helped on a small sample of noisy Portuguese readings. On 200 additional clean recordings it saved one word edit, lost the year in a date and produced less punctuation. Both versions sometimes wrote sentences for signals with no voice.

[Run the benchmark and listen](../lab/asrbench/README.md) · [Frozen protocol](../lab/asrbench/protocol.md) · [All aggregate counts](../lab/asrbench/results/s4.json) · [Training and previous results](large-results.md)

## A date shows why the score needs examples

In the public recording `8655_6390_000017`, the reference gives the day, month and year. These excerpts show the same part of the recording.

| Source | Text |
|---|---|
| Reference | “no dia dezoito de maio de mil setecentos e setenta e três” |
| Base | “no dia de maio de 1773” |
| Released adapter | “no dia de maio de filho legítimo” |

The base dropped the day. The update dropped the year too. Both received eight word edits over the full 38-word reading. The reference spells the year across six words. Replacing that span with “1773” costs five deletions and one substitution. Dropping the entire span also costs six edits. The count alone misses the difference a reader cares about. Listen with `afplay .local/v2/speech/wav/8655_6390_000017.wav` after [preparing the public corpus](../lab/speech/DATA.md).

On another date in `8655_6390_000025`, “13 de novembro” became “treze de novembro”. This earned one fewer edit without changing the date. In `5417_3702_000000`, the base preserved “perscrutando a sombra” and the update changed “a” to “à”. These are selected failure and scoring examples. We have no human assessment of the full set.

## Clean readings

We checked the [public adapter](https://huggingface.co/davia1337/Fonlume-2-ASR-2B/tree/6f8d0f166df6b1e8e1fbd915e3629a69b92cfae9) on 13 December 2026. The 527,992 bytes retrieved anonymously matched the installed file. The entire snapshot passed its checksums. The original 100 Portuguese and 100 English readings reproduced all 400 saved transcripts exactly. The additional set uses the next 100 clips per language in the same seeded sampling order. Both sets use the same four Portuguese and 20 English readers. These are new recordings for this comparison, with familiar voices.

| Readings | Reference words | Base edits | Released edits | WER, base → released | CER, base → released |
|---|---:|---:|---:|---|---|
| Original PT | 3,095 | 98 | 97 | 3.166% → 3.134% | 1.100% → 1.077% |
| Original EN | 2,162 | 37 | 37 | 1.711% → 1.711% | 0.421% → 0.421% |
| Additional PT | 3,195 | 161 | 160 | 5.039% → 5.008% | 2.568% → 2.579% |
| Additional EN | 2,067 | 37 | 37 | 1.790% → 1.790% | 0.614% → 0.614% |
| All 200 PT | 6,290 | 259 | 257 | 4.118% → 4.086% | 1.847% → 1.841% |
| All 200 EN | 4,229 | 74 | 74 | 1.750% → 1.750% | 0.515% → 0.515% |

The primary target was a 0.25 percentage point reduction in mean word error rate (WER) across the two additional sets, subject to quality and latency checks. The observed reduction was **0.016 points**. Portuguese character error rate (CER) also rose by two edits over 17,954 characters. The other checks passed. No voiced input produced empty text.

* On the additional Portuguese readings, three clips improved and two worsened by word count. The 95% paired reader bootstrap interval for released minus base was −0.125 to +0.064 percentage points. Four readers give limited precision. The base made 82 substitutions, 69 deletions and ten insertions. The update made 81, 70 and nine. Exact normalized matches fell from 36 to 35. Both matched the final reference word on 90 of 100 readings.
* In English all 100 additional texts were identical across models. Both made 28 substitutions, five deletions and four insertions. Both matched 77 full readings and 99 final words. Across all 200 English recordings the raw text differed once, only in casing or separators. The low English error rate came from the base.
* On the additional Portuguese set 33 outputs changed. Of those, 26 normalized to the same words. A comma, period, question mark or exclamation point occurred in 55 base outputs and 36 released outputs. Across all Portuguese readings this fell from 116 to 82. These counts measure presentation. Unpunctuated references cannot establish correct punctuation.
* Literal number words appeared 32 times across the Portuguese references and 25 times in English. The base matched 13 and 23 occurrences. The update matched 15 and 23. The [probe](../lab/asrbench/score.py) counts repeated word forms within a clip, covering two to nineteen and multiples of ten through ninety. It gives no credit for digits. Both matched every tracked negation token, 80 in Portuguese and 48 in English. This cannot verify scope or the underlying numeric value.

## The same readings with noise or a pause

We used the first 32 additional clips in each language. Each row compares the same two model settings. Both transformations start with clean speech. The noise is seeded white Gaussian noise at a 10 dB whole-clip signal-to-noise ratio. The pause adds two seconds of zeros at the center of the quietest 40 ms frame in the middle third. All original speech samples remain in order.

| Input | PT errors / 1,033 words, base → released | PT deletions | EN errors / 728 words | EN deletions |
|---|---|---|---|---|
| Clean | 61 → 61 | 28 → 29 | 14 → 14 | 2 → 2 |
| Added noise | 72 → 67 | 25 → 28 | 13 → 13 | 2 → 2 |
| Added pause | 61 → 60 | 28 → 28 | 14 → 14 | 2 → 2 |

The strongest relative result was for noisy Portuguese. Four recordings improved by word count, none worsened. The adapter reduced substitutions from 45 to 38 and insertions from two to one, while adding three deletions. It still made six more word edits on these noisy recordings than on the same clean inputs. English noise happened to remove one edit for both systems. A single seed, four PT readers and synthetic noise give little evidence about real rooms. Final word matches held at 28/32 in PT and 32/32 in EN under all three conditions. The inserted pause can split a word. The experiment covers a full file with a gap, without endpoint detection or a live microphone.

## Conversations and non-speech

| Sample | Clips | Words | Base → released edits | Released WER | Deletions |
|---|---:|---:|---|---:|---|
| NURC-SP, Portuguese | 100 | 1,915 | 132 → 132 | 6.893% | 67 → 68 |
| EdAcc, one Brazilian speaker in English | 16 | 360 | 36 → 36 | 10.000% | 15 → 15 |
| EdAcc, partner | 16 | 279 | 22 → 22 | 7.885% | 13 → 13 |

All earlier conversation totals matched. In NURC-SP two clips improved and one worsened. The number of character edits increased from 489 to 495. These samples cover conversational speech with higher error rates than the reading sets. They cannot isolate accent from topic, overlap, voice or recording equipment.

The 36 controls combine three prompt languages, four generated signals and durations of 0.1, 1 and 5 seconds. In each row below, the value counts inputs with any nonempty output.

| Language prompt | Raw base / 12 | Raw released / 12 | Base with filter / 12 | Released with filter / 12 |
|---|---:|---:|---:|---:|
| Automatic | 1 | 1 | 0 | 0 |
| Portuguese | 2 | 1 | 1 | 1 |
| English | 8 | 8 | 6 | 6 |

The CLI returns empty when peak magnitude is at most one 16-bit PCM unit. That rule handled all nine all-zero inputs. Each model still responded to three sine signals, three single-sample pulses and one noise signal. A 100 ms, 120 Hz tone prompted “Obrigado.” in Portuguese. One second containing a single impulse prompted “I'm gonna go.” in English. These probes test failure modes. They cannot estimate the frequency of false output in everyday use.

**App implication.** Keep outputs available for review and retain the original audio during the active session for checking critical details. A digital silence threshold alone is insufficient for automatic insertion. Test speech detection alongside quiet speech, short intentional messages and clipped words before using it as a gate. Do not infer a preferred language policy from these 36 controls.

## Runtime

Warm times below are milliseconds from an in-memory mono waveform to full output, including the silence filter. Timing alternated the paths on consecutive examples within each reading language, using a single resident model. The run started on AC power and other brief GPU work occurred during measurement. Treat latency as descriptive. No paired speed claim follows.

| Additional recordings | p50 base → released | p95 base → released | p99 base → released | Processing time / audio duration |
|---|---|---|---|---|
| PT | 470 → 484 | 695 → 773 | 790 → 1,297 | 0.0308 → 0.0334 |
| EN | 250 → 266 | 589 → 573 | 793 → 814 | 0.0420 → 0.0426 |

The M4 Pro with 24 GiB RAM on macOS 26.7 processed 532 real clips, 128 transformed replays and 36 generated controls under both settings in 420.91 seconds. Model construction after checksums took 184 ms. This excludes Python startup and does not measure cold disk access. MLX peak was 2.24 GB and process peak RSS was 2.66 GB. System swap in use rose from 1.20 to 2.37 GiB during overlapping workloads. The benchmark used no paid services. No live application, language switches, long sessions, human acceptance or editing times were measured.

## Reproduction and rights

* [Base model](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and [6-bit conversion](https://huggingface.co/mlx-community/cohere-transcribe-2.0-6bit/tree/5084d9c8cb806833dbd92568fb333dfb12a4c49a) under Apache 2.0. The release contains 131,072 trained parameters. We toggled the cross-attention update between zero and 0.25 with the same verbatim decoder, greedy generation, dither zero, known language for speech, 16 kHz audio and 112 generated tokens. No checkpoint selection or training occurred. Both CLI paths matched the benchmark on a fresh-process replay of `8655_6390_000025`.
* [MLS and LibriSpeech](../lab/speech/DATA.md) are attributed public readings under CC BY 4.0. The original Portuguese readers were classified as Brazilian by a prior accent screen. Selection checks the corpus digest, unique PCM, unique normalized text, and separation from training and development by reader and book or chapter. We cannot rule out pretrained-model exposure. All four Portuguese readers and all 20 English readers are common to the original and additional sets.
* The [Tarsila-ASR authors](https://www.isca-archive.org/interspeech_2026/leal26_interspeech.html) distinguish conversational domains. We kept their [first pinned row group](https://huggingface.co/datasets/nilc-nlp/TARSILA-ASR/tree/2785788cf674adc35caf83c297942dab3592a1b8) separate from readings and used [NURC-SP](https://huggingface.co/datasets/nilc-nlp/CORAA-NURC-SP-Audio-Corpus) for local research under CC BY-NC-ND 4.0. [EdAcc](https://arxiv.org/abs/2303.18110) under CC BY-SA 4.0 supplies one [conversation](speech-transfer.md). Neither collection contributed training examples. Only aggregate measurements are shared here. We omit confidence intervals for conversations because independent speaker groups cannot be established for NURC-SP and EdAcc covers one call.
* [Beyond Word Error Rate](https://arxiv.org/abs/2611.16919), a preprint, motivates separating deletions and written form. [HALAS](https://www.isca-archive.org/interspeech_2026/baranski26_interspeech.html) motivates the distinction between synthetic controls and hallucinations in natural speech. These are local diagnostics, separate from those authors' scores. All sources were consulted on 13 December 2026.
* The [scorer](../lab/asrbench/score.py) uses NFC, case folding and Unicode word runs, keeping accents, digits and internal normalized spaces for character distance. It sums Levenshtein edits before dividing by reference words or characters. A second implementation checks each reading. The speaker bootstrap draws the observed number of readers with replacement 10,000 times per language, preserving paired outcomes and recomputing pooled rates with seed 137. The aggregate report includes all percentiles, paired counts and source digests.
