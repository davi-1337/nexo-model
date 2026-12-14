# FLEURS test comparison on native BF16 weights

Does the frozen [S5](S5.md) noise adaptation change read speech recognition compared with its own [Cohere Transcribe 2 base](README.md)? This comparison uses full-strength step 64 and known language. It measures a different runtime from the local 6-bit version. The FLEURS test split serves only for evaluation. No checkpoint, strength or decoding choice is selected here.

[Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd) comes from [Conneau et al.](https://arxiv.org/abs/2205.12446) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The script reads the original audio into mono 16 kHz floating-point samples and normalizes text for scoring. Each recording counts once. Portuguese has 919 recordings of 349 prompts, with 21,471 normalized words. US English has 647 recordings of 350 prompts, with 14,571 words. Different readings of the same prompt are related observations. Speech here is read aloud, so this test cannot establish accuracy for meetings, accented English in Brazil or spontaneous dictation.

## Reproduction

Use the [S5 training environment](README.md) with SoundFile and RapidFuzz installed. Download only the test tables and recordings to a fresh directory. These files are public and do not require authentication.

```sh
set -eu
src=https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data
mkdir -p /workspace/fleurs
for locale in pt_br en_us
do
  curl -q -fLsS --retry 3 "$src/$locale/test.tsv" -o "/workspace/fleurs/$locale.tsv"
  curl -q -fLsS --retry 3 "$src/$locale/audio/test.tar.gz" -o "/workspace/fleurs/$locale.tar.gz"
done
python -u lab/linux/cohere/fleurs.py --batch 64 --base /workspace/cohere \
  --adapter /workspace/s5output/adapter.safetensors --data /workspace/fleurs \
  --out /workspace/fleurs_s5
```

[fleurs.py](fleurs.py) works offline once the files are present. It checks SHA-256 for the two tables, both archives, the base weights and configuration, tokenizer, feature extractor, S5 training scripts and step 64. It reads only listed filenames and refuses incomplete coverage. A failure in one language leaves the other eligible to run. A completed language has a JSON summary and a JSONL file of hypotheses and edit counts. A partial file cannot be mistaken for a complete result. To rerun one language use `--locales pt_br` or `--locales en_us` with a new output directory.

The two decoders share identical frozen encoder outputs, sorted batches and masks. Cross-attention updates are disabled for the base and enabled at strength 1 for S5. Both use verbatim mode, punctuation enabled, no dither, one greedy beam, cache enabled and at most 192 new tokens per chunk. The native extractor splits audio longer than 35 seconds at quiet boundaries. Chunks are joined in time order before scoring. GPU memory errors trigger smaller paired batches. The wall time includes data checks, decompression, scoring and both decodes with a shared encoder. It cannot estimate application latency.

## Audit

Keep per-recording output outside version control. Run this command with the original training manifest and test tables. The audit also accepts local table names ending in `-test.tsv`.

```sh
python lab/linux/cohere/fleurs_audit.py --folder /workspace/fleurs_s5 \
  --data /workspace/fleurs --manifest /workspace/s5/train.jsonl
```

[fleurs_audit.py](fleurs_audit.py) verifies the output hash, rechecks file and prompt identities, matches each score against the original table and checks exact normalized transcript overlap with all 256 training clips. It cannot rule out exposure in the base model's pretraining. WER and CER divide total edit distance by total reference length. Both sides use NFC normalization, Unicode case folding and runs of Unicode word characters joined by single spaces. The reference is the fourth TSV column. CER includes those spaces. Digits and accents are preserved. This explicit scoring policy can differ from leaderboard normalization.

Negative percentage point differences favor S5. Paired 95% percentile intervals use 10,000 bootstrap resamples of sentence IDs with seed 505, grouping all readings of each sentence together. The intervals describe variation across these sentences, without controlling for shared speakers or training seeds. Secondary diagnostics use the original third column. They count exact ordered digit groups when the original has digits and matching final periods, questions or exclamations after stripping closing quotes or brackets. Number words and digits are different spellings here. Literal punctuation matches are dominated by periods.

Run `python -B lab/linux/cohere/fleurs_check.py -v` on CPU for scoring, interval and archive checks. With the local model tokenizer and tables, it also checks both prompts, a 37-second split, the fixed S6 training selection, gradient flow and frozen weights on a small random model. The synthetic audio in those tests never contributes to the reported recognition scores.

## Native S5 results

The full paired runs took 47.29 seconds in Portuguese and 28.25 seconds in English on one NVIDIA A100 80 GB PCIe with PyTorch 2.8.0, CUDA 12.8 and Transformers 5.27.1. No hypothesis was empty or hit the token limit. The single long Portuguese recording split into two chunks. All sample counts matched the source tables.

| Language | Base WER | S5 WER | Difference in points with 95% interval | Base CER | S5 CER | Fewer / more word edits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Brazilian Portuguese | 2.897% | 2.916% | +0.019 [0.000, +0.044] | 1.275% | 1.281% | 0 / 4 |
| US English | 3.644% | 3.596% | −0.048 [−0.102, −0.007] | 1.666% | 1.629% | 6 / 1 |

The absolute change was small. S5 introduced four additional word edits in Portuguese and removed seven net edits in English. It retained the same number of correct digit strings and sentence endings as the base in both languages. This result alone does not justify replacing the base for bilingual use.

| Local artifact | SHA-256 |
| --- | --- |
| S5 adapter | `f6d922d49cc904765450d861a08b5a63980a8fece4803d2f95a814bed9f4ee45` |
| S5 evaluation program | `73d842e6407c856b450c71c077cf0b3a42f092b532f94b074972301cbae2f81a` |
| Portuguese paired outputs | `96b9ab32c3cec962b11c56e4d2fa8b33731736fc4cc715ab02a1addc2a30eefd` |
| English paired outputs | `0cc43ac3183b6fcbc3c5aac146db32f3c8cccb1db4cdbda0ea5dc0dfa0c68931` |

## S6 and S7

[S6](S6.md) reused the same original test audio and BF16 base. [S7](fleurs_s7.py) adds a paired noise condition to test robustness. The two S7 conditions use the same training checkpoint at strength 1. Evaluation verifies the adapter and base hashes, trainer hash and the full training manifest. The manifest must contain more than 100 hours at 16 kHz and use non-FLEURS training IDs. The runner adds the declared sample counts, checks the training split and unique language and recording ID pairs, rejects references to FLEURS in source metadata and excludes any complete normalized training transcript in the test table. These checks cannot identify every relationship between speakers or topics.

From a checkout with the S7 training export in `/workspace/s7output` and test files prepared above, run the following. Each output folder holds a single condition. Use a fresh folder for a repeat.

```sh
python -u lab/linux/cohere/fleurs_s7.py --locale both --out /workspace/fleurs_s7
python -u lab/linux/cohere/fleurs_s7.py --locale both --noise-db 12 --out /workspace/fleurs_s7_noise12
python lab/linux/cohere/fleurs_audit.py --candidate s7 --training /workspace/s7output \
  --data /workspace/fleurs --folder /workspace/fleurs_s7 --verify-audio
python lab/linux/cohere/fleurs_audit.py --candidate s7 --training /workspace/s7output \
  --data /workspace/fleurs --folder /workspace/fleurs_s7_noise12 --noise-db 12 --verify-audio
```

Use `--locale pt_br` and `--locale en_us` in separate processes to assign each language to a different GPU. They write separate files in the shared condition folder. The optional `--verify-audio` switch rebuilds the float samples from the original archives and checks every clean and transformed audio SHA-256. With only the local tables, use the same audit without that switch to check result integrity and score calculations.

The clean condition forwards each source waveform unchanged. For the synthetic condition, hash the UTF-8 string `S7/` followed by the WAV filename using SHA-256 and interpret the full digest as a big-endian integer. Seed NumPy PCG64 with that value. Generate standard normal samples in float64, remove their mean and scale them using the RMS of the whole recording, including pauses, to achieve a 12 dB signal-to-noise ratio. Apply a common gain to the mix only when its peak exceeds one. Cast to float32 for both decoders. This procedure keeps the perturbation independent of rank, order and batch size. White noise alone cannot represent background conversations, room acoustics or microphone distortion.

Run `python -B lab/linux/cohere/fleurs_s7_check.py -v` to test noise level, deterministic filenames, peak control, metadata exclusions, complete regrading and changed-checkpoint detection on CPU. The synthetic test metadata exercises the duration rule. Only the actual training export can establish training volume.
