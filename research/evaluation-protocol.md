# Evaluation protocol and observed results

13 December 2026. Compare each candidate with its own frozen control on the same inputs. Keep the [development decisions](training-methodology.md) separate from the [reused evaluation samples](datasets.md). These are offline component tests.

## Recognition

Use 16 kHz mono audio, a known language, greedy decoding and a 112-token ceiling. The [scorer](../lab/speech/evaluate.py) case-folds NFC text, extracts Unicode words and joins them with spaces. Divide summed edit distances by total reference words for WER and by characters including spaces for CER. The scores below show word errors **before → after** adaptation on 100 readings per language.

| Fit | Portuguese / 3,095 words | English / 2,162 words |
|---|---:|---:|
| [S1](../lab/speech/results/holdout.json) | 931 → 1,102 | 185 → 235 |
| [S2](../lab/nano/results/holdout.json) | 148 → 172 | 42 → 46 |
| [S3 Mac](../lab/large/results/holdout.json) | 98 → 105 | 37 → 37 |
| [S3 A100](../lab/large/results/cuda/holdout.json) | 98 → 97 | 37 → 37 |

The required WER reductions were two percentage points per language for S1, one mean point for S2 and 0.25 mean points for S3. All four fits fell short. [S3's only A100 gain](large-results.md) changed “IX” to “nove”. Both S3 updates ran on the same six-bit Mac base. The paired 95% WER intervals resample readers 10,000 times, with only four Portuguese and 20 English readers. Warm processing times start from audio in memory. The S3 replay checked text identity after an interrupted timing run.

## Editing

On the 108 authored messages, count exact clean copies, exact repairs and other changes to inputs needing repair. Utility equals repairs minus four per changed clean message and one per wrong edit. Copy scores zero. Character error here uses the original target strings. For paired comparisons, [resample scenario families together](../v2edit/metrics.py). [Number and polarity flags](../v2edit/metrics.py) can miss swapped owners and lost conditions.

| System | Kept / 60 | Fixed / 48 | Wrong edits | Flags | Utility |
|---|---:|---:|---:|---:|---:|
| [E4 selected](results/edit-evaluation.json) | 60 | 9 | 0 | 0 | 9 |
| [G1 base](results/rewrite-test.json) | 43 | 5 | 11 | 6 | −74 |
| [G1 tuned](results/rewrite-test.json) | 50 | 38 | 6 | 4 | −8 |
| [N1 base](results/nanbeige-eval.json) | 35 | 2 | 25 | 38 | −123 |
| [N1 tuned](results/nanbeige-eval.json) | 48 | 7 | 6 | 11 | −47 |

G1 and N1 scores use trimmed batch outputs capped at 96 tokens. Six tuned N1 test outputs reached the cap. The [serial path](../v2edit/nanbeige.py) falls back to the input on truncation. One of its first 24 tuned results differed from batch output. The compact N1 variant missed the [development CER limit](experiment-registry.md). These measurements exclude key release, insertion and human acceptance.

### N2 follow-up

The [second fit](results/nanbeige-n2-eval.json) with a mixed 4/6/8-bit MLX backbone and a full precision adapter scored 56/60 unchanged and 39/48 exact repairs. The 108 inputs include three language groups of 20 clean and 16 repair items each. PT-BR scored 18 and 12, English 19 and 15, mixed 19 and 12. There were seven wrong edits, six numerical or condition flags, no truncations and utility 16. Test CER was 2.09%. Exact gains over the identical base were +58 with a paired family bootstrap range of +43 to +73. Against G1 it was +7, range −2 to +17. The 5,000 resamples use seed 214 over 24 families and count exact matches, with varying sample sizes. Training data and evaluation families were separated. Use of this test across generations, shared generation rules, small sample sizes and selection bias still limit inference.

A four-bit output head reduced the weight file from 2,489,539,448 to 2,234,341,971 bytes. On development, CER rose from 16.77% to 18.13% despite equal fix and copy counts. This exceeds the 0.5 percentage point tolerance. On test the smaller model retained 55 and fixed 39. The selected MLX base is 70.1% smaller on disk than the original BF16 shards. There is no matched generation comparison to BF16. See [training and runtime differences](licensing.md).

A [post hoc review filter](../v2edit/review.py) declines unsupported digits, certain multiple-number changes, condition differences, missing words without cues and large expansions. On the same [batch results](results/nanbeige-n2-review.json), it kept all 60 clean items, fixed 27 and made three wrong edits. Zero flags by this heuristic does not establish safety. Its thresholds were written after viewing the errors. A fresh test is essential. A line emitted by the CLI is always a suggestion requiring review.

The clean replay then showed that the first rule counted the two parts of a time such as “14h15” separately. The [revised default](results/nanbeige-n2-review-v2.json) treats the time as a unit and accepts number changes only if the entire proposed message equals the result of replacing adjacent numeric repairs. This fixed the time probe and blocked other valid, less explicit repairs. Exact fixes fell from 31 to 26 on development and rose from 27 to 28 on test. Both retained 60/60 clean cases. Keep both reports and treat this as regression testing.

## Faster verification

The [lookahead implementation](../v2edit/lookahead.py) uses up to 16 input tokens per proposal, finds the longest matching output suffix up to eight tokens, checks causal argmax predictions in parallel and removes unaccepted positions from all 44 KV caches. Each request gets a fresh cache. This follows [prompt-based speculative decoding](https://arxiv.org/abs/2612.01605). It needs no separate draft model. Floating point behavior can differ between shapes.

After warm-up, alternate which decoder goes first for each of the 108 test prompts. The [N2 replay](results/nanbeige-n2-speed.json) had zero output disagreements. Median latency fell from 532.58 to 290.57 ms, p95 from 736.42 to 386.54 and p99 from 847.95 to 464.90. Total elapsed fell from 59.71 to 32.83 seconds. Timing covers tokenization, generation and detokenization, excluding loading, the review filter, speech recognition, UI and insertion. The [N1 replay](results/nanbeige-speed.json) also matched, but p95 increased from 2,080 to 2,363 ms. Draft verification can slow a model that rarely copies.

## External text stress tests

The [full-count report](results/nanbeige-n2-external.json) includes unprocessed examples in every denominator. The short-message protocol copies inputs of at least 96 tokens, reserved prompts and outputs that reach the cap. We use known oral transcripts and greedy N2, without the post hoc CLI rules. The [transfer script](../v2edit/transfer.py) records bypasses and caps before scoring. These runs assess text editing only.

| Suite | Exact / total | Bypassed / capped | What went wrong |
|---|---:|---:|---|
| [UtterMark](https://github.com/davi-1337/uttermark/tree/934b1ce3eb71e6555e773c16da9265ec3f2a1d7f) | 57 / 102 | 0 / 0 | Four of 33 clean cases changed, 24 alarms |
| UtterMark German supplement | 30 / 34 | 0 / 0 | Three alarms. German was outside training |
| [Dictation Cleanup](https://github.com/AbhishekBarali/dictation-cleanup-dataset) | 195 / 374 | 168 / 0 | 167/184 clean unchanged, 28/190 edits matched, 29 damage flags |
| [AASR-Bench](https://huggingface.co/datasets/Andrew0425/AASR-Bench) English transcripts | 55 / 407 | 139 / 1 | 53/54 clean unchanged and 2/353 edits matched. CER 28.11% |

The AASR result is literal agreement with a reference, **not an AASR score**. We did not run the audio track, Chinese split or official judge. This adapter frequently falls short on long-form restructuring. See the [comparison with published evaluations](state-of-the-art.md) for GSR-Bench and Tarsila-ASR. We could not verify a complete GSR-Bench distribution. The speech test used 100 NURC-SP clips from the Tarsila source. It cannot stand for the full 62,094-clip suite.

After the [editor setup](deployment-macos.md), use an adjacent UtterMark checkout at the listed revision and the pinned public text sources. The model and scoring are local. The script checks scorer and data hashes. The text report goes to `.local/v2/nanbeige/n2-external.json`. The filenames in the release describe N2. For an independent replication, keep a separate checkout.

```sh
git clone https://github.com/davi-1337/uttermark ../uttermark
git -C ../uttermark checkout 934b1ce3eb71e6555e773c16da9265ec3f2a1d7f
.venv/bin/python external/evaluate.py fetch-text
HF_HUB_OFFLINE=1 .venv/bin/python -m v2edit.transfer
```
