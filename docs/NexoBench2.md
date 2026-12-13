---
license: cc0-1.0
language: [pt, en]
size_categories: [n<1K]
configs:
- config_name: v2
  default: true
  data_files:
  - split: test
    path: v2/bench.jsonl
- config_name: v1
  data_files:
  - split: test
    path: bench.jsonl
---

# NexoBench

A model can keep a number and still reverse the sentence around it. This benchmark pairs each intended message with a plausible wrong answer. The negative is a check on the scorer. Never feed it to an editor.

Version 2 has 102 original synthetic texts, 34 each in Brazilian Portuguese, English and mixed language. They come from 19 topic families held apart from [NexoCorpus](https://huggingface.co/datasets/davia1337/NexoCorpus). All 102 passed the automated structural audit. Topics are separate, editing patterns overlap and the public examples were visible during development. This is an open benchmark with no speakers, recordings, recognizer outputs or human judgments.

## Run

Check out [the frozen source](https://github.com/davi-1337/nexo-model/tree/b20d80834490310f482d0647579abf72bc300021). Use Python 3.12, run `uv sync --locked`, then `uv run --offline python corpus2.py`. Compare the benchmark SHA-256 to `v2/SHA256SUMS` at this revision.

Feed only `verbatim` to the system. Save a JSON object keyed by every row's `id`. Each value should contain `text` (string) and `review` (boolean). In a shell with shasum, run:

```sh
uv run --offline python bench2.py predictions.json --split bench --frozen "$(shasum -a 256 predictions.json | cut -d ' ' -f1)"
```

The scorer checks the minimum character edit distance divided by each reference length, drift in protected details, repair accuracy and missing Review decisions. `alternatives` contains the intended text, `negatives` contains a controlled wrong version and `review_required` flags ambiguity. Language spans use Unicode code points with exclusive ends. Prefixes illustrate causal text, without timing. Group paired comparisons by family within each language. An alarm is a reason to inspect the output. It can miss errors and flag valid paraphrases.

Use the v1 config for the previous 54 public cases or retrieve their [original revision](https://huggingface.co/datasets/davia1337/NexoBench/tree/5856013ac2de8d89cd20d8872170b2090d5e0c35). The original synthetic rows are available under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) including modification, training and redistribution. Keep these examples out of training for valid comparisons. Code is Apache-2.0.
