# Paired speech metrics for FonLume 4

[voice_metrics.py](voice_metrics.py) compares systems from per-recording counts on CPU. It reads no transcripts, predictions or audio. Keep individual logs on the evaluation machine. The output JSON holds aggregate scores, protocol checks, file hashes and run metadata.

## Run

Use Python 3.12 with NumPy. From the repository root, run the tests first. The fixture counts are synthetic and include full-size runs for both tasks.

```sh
.venv/bin/python -B lab/fonlume4/test_voice_metrics.py -v

.venv/bin/python -B lab/fonlume4/voice_metrics.py fleurs \
  --model control=/path/to/clean-training-run \
  --model robust=/path/to/noise-training-run \
  --out .local/v4/fleurs-summary.json

.venv/bin/python -B lab/fonlume4/voice_metrics.py conversation \
  --base /path/to/mac-base \
  --model robust=/path/to/mac-adapter \
  --out .local/v4/conversation-summary.json
```

Use any distinct model names. Add one `--model NAME=DIR` per adapter. The report compares each adapter to its base and each later adapter to each earlier one. For example, `robust-vs-control` means robust minus control. Negative word or character error deltas favor the candidate. Each output path must be new. The default bootstrap seed is 505. Override it with `--seed` for a sensitivity check.

## FLEURS

Each directory contains the four count files from [voice_evaluate.py](voice_evaluate.py), named `pt_br-clean.jsonl`, `pt_br-noise.jsonl`, `en_us-clean.jsonl` and `en_us-noise.jsonl`. Bring the matching four `.json` files as well for provenance checks.

| Test language | WAV files per condition | Sentence IDs | Reference words |
|---|---:|---:|---:|
| Brazilian Portuguese | 919 | 349 | 21,471 |
| US English | 647 | 350 | 14,571 |

A row identifies a recording by `name` and sentence by `sid`. The `base` and `adapted` objects contain `words`, `chars`, `edits`, `ins`, `sub`, `delete`, `char_edits`, `empty`, `exact`, `chunks` and `capped`. The loader verifies coverage, unique WAV names, edit arithmetic, counts and matching references by length, chunk count and ID. It tolerates reordered files. A per-recording `pcm_sha256` must agree across models for each condition and change between clean and noisy audio. The companion JSON files must agree on the source revision, archive and table hashes, evaluation script, settings and per-model weights. They also bind each score file to its digest.

Older runs may omit all PCM hashes or all companion JSON files. The metadata explicitly records these gaps. Partial coverage fails validation. Counts and digests cannot establish that the waveform has exactly 12 dB SNR, that two texts with equal counts are identical or that a scorer normalized text correctly. See the [original scorer](../linux/cohere/fleurs.py) and [noise generator](../linux/cohere/fleurs_s7.py) for those steps. FLEURS measures read speech.

### Interpret the report

- `cells` contains total edits and reference lengths, word and character error rates, exact matches, empty responses, capped chunks and paired improvements, regressions and ties in word edits. A tie permits different transcripts.
- `base_audit` compares the frozen-base counts of every run to the first one per recording. It reports mismatch counts by field and the associated score changes. `base_identical` is null for a single run. When counts differ, each adapter retains its own matched baseline. Inspect such differences before attributing small gains to training.
- `macro` averages the two language rates equally for each condition. Each language rate divides summed edits by summed reference length. `noise_minus_clean_delta` measures the extra change in the candidate's advantage under noise.
- `protocol` implements the [frozen rule](protocol.md) on point estimates. Macro WER must improve by at least 0.05 percentage points at 12 dB, and neither clean language may worsen by more than 0.05 points. Report the paired intervals alongside that decision. A passing point estimate alone gives no guarantee of improvement on future speakers.

For every comparison the code uses 10,000 paired bootstrap draws with PCG64. Each draw samples sentence IDs with replacement and keeps every reading of each sampled ID. All conditions and models share those weights. IDs occurring in both languages share weights across languages too. Locale-specific IDs form separate strata of their original size. A singleton stratum consequently contributes once to every draw. The macro and noise contrasts use the paired rates within each draw. The 95% intervals use the 2.5th and 97.5th percentiles with linear interpolation. They describe variation across prompts and do not account for shared speakers, alternative noise seeds or training randomness.

## Conversation diagnostics on Apple Silicon

Each directory from [conversation.py](conversation.py) contains `settings.json`, `pt.jsonl` and `en.jsonl`. Keep one complete run per directory. The evaluator checks indexes, exposure flags, sample counts, blocks, reference lengths and the script hash across runs. If `metadata.same_runtime` is false, verify that runtime revisions preserve decoding and parameters before interpreting any difference.

- `shards.pt` covers the 3,654 NURC-SP clips in Tarsila-ASR test shard 0. The first 100 clips form the previously inspected subset. The file lacks usable speaker and session IDs. Bootstrap groups of 50 adjacent clips give a sensitivity check. They cannot establish speaker independence.
- `shards.en` covers 1,641 EdAcc clips from validation shard 5. The scorer removes uppercase nonlexical annotations before normalization and clusters clips by conversation. Conversation C55 was previously inspected.

Each shard includes `all`, `new` and `previous` results. Empty references still contribute insertion errors. The report counts bootstrap draws with a positive denominator and leaves intervals null for a single group, including C55. Few groups give coarse intervals. These diagnostics apply only to the specified shards.

`timing` measures transcription calls, including their first invocation. `all.timing` also shows the first call for that shard separately and summarizes the remaining calls under `after_first`. Model loading is measured separately in the runner log. The FLEURS companion timings cover batched evaluation of both arms and cannot estimate end-user latency.
