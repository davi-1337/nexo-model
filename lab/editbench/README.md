# Does the editor know when to stop?

On 13 December 2026 we replayed both decoders from the [public N2 adapter](https://huggingface.co/davia1337/Fonlume-2-Edit-3B/tree/f74b37840ab4e1fd30a56a931393babbb174cac1). An answer counts as an exact fix only when the entire result matches a single written reference. A clean message has an identical reference. On the same items, copying the transcript always keeps 60 clean messages and fixes zero of 48.

| Language | Raw keep | Raw fix | Checked keep | Checked fix | Raw / checked exact |
|---|---:|---:|---:|---:|---:|
| Brazilian Portuguese | 18/20 | 12/16 | 20/20 | 10/16 | 30 / 30 of 36 |
| English | 19/20 | 15/16 | 20/20 | 10/16 | 34 / 30 of 36 |
| Mixed PT and EN | 19/20 | 12/16 | 20/20 | 8/16 | 31 / 28 of 36 |
| All languages | 56/60 | 39/48 | 60/60 | 28/48 | 95 / 88 of 108 |

**Best uses.** English led in exact changes. The model removed all six tested hesitations and fixed three of three restarts. All nine of these changes survived the checks. The samples are small. No test here measures spontaneous speech or asks a human to rate cohesion.

**Failures.** The model changed all three ambiguous messages and only one of three numeric corrections was exact. The checks rejected all three numeric edits and protected all three ambiguous messages. Cases with a number or negation pattern different from both source and reference fell from six to zero. That indicator misses changes to the owner or scope of an action.

**Why the totals differ.** Of 48 edit requests the raw output had 39 exact changes, two copies and seven other changes. The checked path made 28 exact changes and three other changes, leaving 17 untouched. Versus copy, the paired gain in exact messages was +35 raw and +28 checked. The 95% percentile intervals were +19 to +49 and +16 to +40 over 5,000 resamples of 24 scenario families. Character error rates were 15.60% for copy, 2.09% raw and 6.56% with checks. A character distance cannot indicate whether a changed deadline is acceptable.

## How fast was a suggestion?

One Apple M4 Pro with 24 GB and macOS 26.7. MLX 0.32.5, mixed 4/6/8-bit weights, shared 22-layer stack run twice, greedy decoding, 96-token limit with source fallback, one warm-up per path. Each draft from the input is checked against causal logits before reuse. Order alternates by example. All 108 accelerated outputs matched the corresponding serial outputs byte for byte.

| Decoder | Warm p50 | Warm p95 | Warm p99 | Total over 108 |
|---|---:|---:|---:|---:|
| Serial greedy | 516 ms | 695 ms | 779 ms | 57.44 s |
| Verified copy, 16 tokens | 262 ms | 340 ms | 465 ms | 29.46 s |
| Verified copy plus legacy checks | 262 ms | 340 ms | 465 ms | 29.46 s |

Load and verification took 1.67 s after imports. MLX peak allocation was 2.88 GB. One run cannot establish a reliable tail estimate. Times exclude recording, speech recognition, insertion and human review.

## Reproduce

Start with the [corpus instructions](../../research/corpus-card.md) and the [frozen protocol](protocol.md). The 108 authored test cases reuse the corpus generation mechanism and were used in earlier releases. Treat these results as regression checks.

```sh
uv sync --locked
.venv/bin/python -m v2edit.nanbeige_base
.venv/bin/python fonlume.py fetch edit --revision f74b37840ab4e1fd30a56a931393babbb174cac1
.venv/bin/python -B lab/corpus/build.py --fetch
HF_HUB_OFFLINE=1 .venv/bin/python -B lab/editbench/run.py
```

Compare `.local/v2/editbench/e5.json` with the [aggregate report](results/e5.json). The command pins the weights independently and calls the original N2 methods even when the interactive editor changes. [Scoring code](../../v2edit/metrics.py) · [Review rules](../../v2edit/review.py) · [Check the ASR comparison](../asrbench)
