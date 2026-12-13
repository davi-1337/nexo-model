# External checks on DizFIO

DizFIO B left all 184 clean messages alone in the public Dictation Cleanup test. Then I fed it the 190 messages that needed a change. It left all of those alone too. A model that copies the input would have done exactly as well. The [follow-up experiment](../docs/cleanup.md) learned to select formatting edits on the upstream **training** set. I froze it before scoring the public test as DizFIO C. I then tried a [rank-16 adapter](../docs/d.md) called DizFIO D. It made more correct edits and damaged more messages.

Results from 13 December 2026 on Apple M4 Pro, 24 GiB, macOS 26.7. These are local runs of the experimental editors. The original Nexo-1 adapter and the shipping app use different editing paths. No human judges or cloud inference participated.

| Benchmark | Local run | What can be compared |
|---|---|---|
| [Dictation Cleanup](https://github.com/AbhishekBarali/dictation-cleanup-dataset/blob/a587a62960bc40b24c717c2524d03062c9208ffa/SCORING.md) | C preserved **179/184**, made **12/190** required edits and triggered **4/374** damage flags. D scored **136/184**, **38/190** and **65/374**, respectively. | Upstream scorer on every public row. SpeakoFlow Mini preserved 164 and made 90 correct edits. |
| [AASR-Bench](https://huggingface.co/datasets/Andrew0425/AASR-Bench/tree/802577d4ee1424653b0152e9e37b7b4a1fa5efbf) | B and C matched **54/407** English and **76/510** Chinese clean texts from supplied oral text. Whisper Base + B matched **2/40** on a separate English audio sample. | Local text diagnostics only. No official rubric score. |
| [Tarsila-ASR](https://huggingface.co/datasets/nilc-nlp/TARSILA-ASR/tree/2785788cf674adc35caf83c297942dab3592a1b8) | Small Q5_1 + B produced **295/1,915** word errors on 100 NURC-SP clips. | On those same 100 clips, the authors’ fine-tuned large model had **100/1,915** errors. |
| [GSR-Bench](https://arxiv.org/pdf/2610.41292) | No run. I could not locate an official downloadable speech test set or evaluation package. | Table 1 reports **4.54/5** for TeleASR followed by an LLM on GSR-Refine. Other tracks use different metrics. |

## What did the scorer reward?

The scoring and hash checks include a local test suite. Run `uv run --locked --offline python -m unittest external.test_evaluate`.

I regraded the eight sets of [released predictions](https://github.com/AbhishekBarali/dictation-cleanup-dataset/tree/a587a62960bc40b24c717c2524d03062c9208ffa/model-outputs/heldout-374). The counts matched the published scoring guide. Every input was scored, including requests for manual review. B flagged 149. C never requests review. A damage flag means the output dropped a word present in both input and reference. An otherwise correct edit may have several accepted renderings.

| System | Clean retained /184 ↑ | Required edits correct /190 ↑ | Damage flags /374 ↓ |
|---|---:|---:|---:|
| Copy | 184 | 0 | 0 |
| DizFIO B | 184 | 0 | 0 |
| DizFIO C | 179 | 12 | 4 |
| DizFIO D | 136 | 38 | 65 |
| C without the classifier | 158 | 26 | 32 |
| flow-ft | 164 | 90 | 36 |
| gemma4-e2b | 163 | 21 | 21 |
| qwen35-08b-base | 159 | 8 | 26 |
| qwen35-9b | 160 | 48 | 28 |
| s1-mini-ours | 27 | 10 | 203 |
| s1-mini-own | 45 | 15 | 197 |
| sotto-lfm25-ours | 18 | 10 | 269 |
| sotto-lfm25-own | 22 | 6 | 262 |

The final four entries compare prompts within two model families. The 374 authored examples represent one annotator's judgments. The paper also includes 28 unreleased rows. The 123-case public benchmark overlaps this set. I counted each public example once. C missed 178 required edits and changed five clean inputs, enough to rule out automatic use. A future comparison needs an independent test because these results motivated model development.

## Could the training text explain that change?

I checked all 374 public test records against the 2,714 fitting examples and 623 validation examples used for C. I compared inputs with inputs and primary answers with primary answers after folding case and collapsing whitespace. One test input and one reference normalized to empty. No nonempty string matched, even at a RapidFuzz ratio of 90 or above. This check cannot exclude semantic or template overlap. Of 44 fictional test personas, 34 also appear in fitting and nine in validation. None of this establishes what a pretrained language model saw.

To estimate how sensitive the results were to the mix of writing styles I resampled fictional personas 10,000 times with replacement, preserving all paired outcomes for each persona. The seed was 20261213. Each clean and required-edit subset has 42 groups. Damage uses all 44. Intervals are the middle 95% of the paired bootstrap estimates, in percentage points. They describe this authored collection and do not provide uncertainty over speakers or people using dictation.

| C minus baseline | Clean retained ↑ | Required edits correct ↑ | Damage flags ↓ |
|---|---:|---:|---:|
| Copy | −2.72 [−5.37, −0.59] | +6.32 [+2.53, +9.62] | +1.07 [+0.23, +2.31] |
| Ungated C | +11.41 [+6.42, +17.95] | −7.37 [−12.14, −3.83] | −7.49 [−11.17, −4.80] |
| flow-ft | +8.15 [+4.55, +12.65] | −41.05 [−48.20, −32.91] | −8.56 [−11.84, −5.77] |

Run `uv run --locked --offline python -m external.compare` after generating C's outputs below. To score another frozen run on the same rows add `--predictions FILE --frozen SHA256`, with one JSON object containing `id` and `text` per line. The runner checks the full file digest and requires every test ID exactly once.

### Length check before testing a generative editor

A token limit can truncate a long message even if the opening is correct. Use the author's length labels, pooling the 52 rows marked `500_plus` with the four marked `800_plus`. The resulting group has 26 clean and 30 edit cases. Keep all outputs in the denominator. Count any generation cap hits separately. Report clean retention, edit accuracy and damage in each band.

I froze those bands in [42e01d3](https://github.com/davi-1337/nexo-model/commit/42e01d3) before D finished training. The following counts include one output that hit the generation limit. Three outputs were empty, including two from nonempty inputs. No rows were dropped.

| Upstream length band | C clean retained | D clean retained | C edits correct | D edits correct | C damage | D damage |
|---|---:|---:|---:|---:|---:|---:|
| Under 50 | 70/73 | 59/73 | 6/80 | 26/80 | 1/153 | 15/153 |
| 50–199 | 40/40 | 25/40 | 4/40 | 5/40 | 0/80 | 25/80 |
| 200–499 | 43/45 | 31/45 | 2/40 | 5/40 | 3/85 | 14/85 |
| 500+ | 26/26 | 21/26 | 0/30 | 2/30 | 0/56 | 11/56 |

D got 20 more edits right in the shortest band alone. Its worst damage rate was 25/80 in the next band. The same paired bootstrap gives the following differences in percentage points.

| D minus baseline | Clean retained ↑ | Required edits correct ↑ | Damage flags ↓ |
|---|---:|---:|---:|
| C | −23.37 [−30.91, −17.13] | +13.68 [+5.62, +20.37] | +16.31 [+12.90, +20.20] |
| flow-ft | −15.22 [−21.11, −9.63] | −27.37 [−36.30, −20.54] | +7.75 [+3.46, +11.88] |

The frozen outputs for D had SHA-256 `6a4d2cea01d71dcebafecd59d73f49b9d54eb74a0c0ffd455a2d961b6ef5f534`. Use the [D training and inference recipe](../docs/d.md) to generate predictions locally. The public test was already familiar from B and C. These are follow-up experiments on the same collection.

## What happens when the input comes from speech?

I scored the supplied oral text against the cleaned target in all 917 AASR-Bench records. Mean character distance is the arithmetic mean of Levenshtein distance divided by target length, preserving case, spaces and punctuation. Lower is better. Valid alternative wordings may score poorly. The Chinese rows are an out-of-language control.

| AASR input | Copy | B | C | C without classifier |
|---|---:|---:|---:|---:|
| English oral text, 407 | 0.403962 | 0.403311 | 0.402501 | 0.379927 |
| Chinese oral text, 510 | 0.568000 | 0.568000 | 0.568000 | 0.567858 |

The paper reports that 16.36% of the full benchmark was recorded manually and the rest synthesized. I did not infer individual recording provenance. I replayed the first five English recordings in file order from each of eight English scenes. Raw Whisper Base and its output edited by B both scored 0.228245 mean distance to the clean text, with two exact matches each. B requested 23 reviews. No recordings were skipped. [Jiang et al., Tables 3 and 12](https://arxiv.org/pdf/2607.28175) use 6,637 rubric questions, Gemma-4-31B-IT and majority voting. Their Qwen3-ASR-1.7B setup scores 79.95 Overall with the 1B refiner and 83.42 with the 4B refiner. These judge scores cannot be inferred from character distance.

For Brazilian Portuguese I used the first complete row group of shard zero, 100 spontaneous NURC-SP recordings totaling 709.114 seconds. No empty or discarded output. I case-folded text and extracted Unicode word runs. I computed unit-cost word edits per clip, then divided the sum by the 1,915 reference words. I checked the published index by reference text and duration before joining the [authors’ outputs](https://github.com/nilc-nlp/tarsila-asr/tree/2996a60ca6ba17064eb508f0f010405030979f71/h100) by ID. Only the Small systems ran here. The other two rows rescore published predictions.

| System | Word errors | Pooled WER | Mean per-clip WER |
|---|---:|---:|---:|
| Whisper Small Q5_1 | 295 | 15.405% | 16.818% |
| Whisper Small Q5_1 + DizFIO B | 295 | 15.405% | 16.818% |
| Whisper large-v3 | 159 | 8.303% | 9.715% |
| Whisper large3-ft-75k | 100 | 5.222% | 5.935% |

B requested one review. [Leal et al., Table 4](https://www.isca-archive.org/interspeech_2026/leal26_interspeech.pdf) report 15.40% WER for large3-ft-75k across their full suite with a different normalizer. The paper lists 62,094 clips. The pinned Hub test split reports 62,111. The similar-looking 15.405% above is from a single source and cannot support a tie. The test clips can share speakers. These are descriptive comparisons without speaker-level confidence intervals.

I checked the GSR preprint, GitHub and the Hub for the authors’ speech benchmark. The paper describes a mix of public and proprietary scenarios. The named judges include GPT-4o and DeepSeek-v4. Substituting other data or judges would yield a different test. I found no verified live global ranking across the four tasks.

## Reproduce on Apple Silicon

From the model repository root, run the [DizFIO C training steps](../docs/cleanup.md) first if using the optional candidate argument. Swift 6.3.3 and Python 3.12 were used. The fetch commands cache pinned inputs and the published scoring scripts under `.local/external`. Every download is checked against a SHA-256 digest before use. The evaluation step runs the verified upstream Python scorer. Inspect it before running.

```sh
uv sync --locked
make dizfio
uv run --locked --offline python external/evaluate.py fetch-text
uv run --locked --offline python external/evaluate.py text --candidate cleanup.py
```

Omit `--candidate cleanup.py` for B alone with peers. For audio, use FFmpeg 9.1 and the [Nexos replay CLI](https://github.com/davi-1337/nexo/tree/7d5a7930fffd97ce94e9f124503430a442a54813). The recorded version had the same Audio.swift and Replay.swift sources as that revision. Both languages use the complete file in one pass, locked language, greedy Metal decoding, 16 kHz mono PCM. The downstream editor receives the raw recognition field. The app's own editing pass is excluded. This test measures final accuracy only.

```sh
make -C ../nexo profile-assets .build/replay
uv run --locked --offline python external/evaluate.py fetch-audio
uv venv --python 3.12 .local/external/venv
uv pip install --python .local/external/venv/bin/python rapidfuzz==3.14.3 pyarrow==22.0.0
PY=.local/external/venv/bin/python
"$PY" external/evaluate.py pt --replay ../nexo/.build/replay
"$PY" external/evaluate.py published-pt
"$PY" external/evaluate.py en --replay ../nexo/.build/replay
```

The local runs used `sandbox-exec -p '(version 1)(allow default)(deny network*)'` before the Python command. Only setup and downloads require a network. For clean-room reruns start with an empty local cache. Recordings and outputs stay in ignored storage. The 40 English WAVs are verified against the digest-pinned upstream manifest. The Brazilian shard is about 633 MB.

## Sources and use

Abhishek Barali's [Dictation Cleanup Dataset](https://github.com/AbhishekBarali/dictation-cleanup-dataset/tree/a587a62960bc40b24c717c2524d03062c9208ffa) is CC BY 4.0. The experiment scores outputs against its supplied references. The AASR data card asserts no redistribution license. The [NURC-SP source](https://huggingface.co/datasets/nilc-nlp/CORAA-NURC-SP-Audio-Corpus) is CC BY-NC-ND 4.0. Speech was used solely for local noncommercial research evaluation. No third-party example, audio, derived transcript, external grader source or fitted weight is distributed here. This report contains aggregate results. The scripts do not train on external test cases.
