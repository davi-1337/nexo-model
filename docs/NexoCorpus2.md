---
license: cc0-1.0
language: [pt, en]
size_categories: [n<1K]
configs:
- config_name: v2
  default: true
  data_files:
  - split: train
    path: v2/train.jsonl
  - split: validation
    path: v2/dev.jsonl
- config_name: v1
  data_files:
  - split: train
    path: train.jsonl
  - split: validation
    path: dev.jsonl
---

# NexoCorpus

How do you tell a false start from a word someone meant to repeat? Try editing “Wait, wait, we have time.” Both instances of “wait” belong in the message.

Version 2 contains **synthetic text only**. It covers hesitations, restarts, corrections, questions, repeated words, unfinished thoughts, uncertainty and technical language. I wrote scenarios and contrastive alternatives, then expanded them locally. Each scenario family stays in one split, including translations and variants with different fillers.

| Split | Families | Brazilian Portuguese | English | Mixed |
|---|---:|---:|---:|---:|
| Train | 38 | 192 | 192 | 192 |
| Validation | 17 | 30 | 30 | 30 |

Use only `verbatim` as input. The clean answer is in `alternatives`. The negative changes one intended detail. A row marked `review_required` needs clarification even if the draft exactly matches the source. Prefixes are text boundaries, not measured audio times. Language spans use Unicode code points with exclusive ends. There are no microphone recordings, human judgments or recognizer outputs.

Version 2 adds `category`, `negatives` and `review_required` to the original format. Every row carries source, rights, consent, group and review fields. All 666 rows passed automated checks. The audit rejects cross-split similarity at 90 or higher on RapidFuzz's case-folded ratio. The maximum including [NexoBench](https://huggingface.co/datasets/davia1337/NexoBench) was 71.64. The same corruption patterns occur across splits. Do not infer speech quality, accent coverage or editing time.

## Rebuild

Check out [the exact generator and scorer](https://github.com/davi-1337/nexo-model/tree/b20d80834490310f482d0647579abf72bc300021) with Python 3.12, then run `uv sync --locked` and `uv run --offline python corpus2.py`. Compare the printed hashes to `v2/SHA256SUMS` from this release. The default config is v2. The original 540 train and 80 validation rows remain under the v1 configuration and at their [original revision](https://huggingface.co/datasets/davia1337/NexoCorpus/tree/cda8f3baecebdafb372518aeade151f00a0653a1).

The original synthetic rows are dedicated under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/), including training, modification and redistribution. Code is Apache-2.0. No third-party audio, weights or private material is included.
