# FonLume 4 Cadence

This exploratory training extension targets spoken formatting and corrections with more than one change of mind. The initial development run exposed a missed line break in Portuguese. We expanded the training material after learning of that failure. The original development examples are unchanged, so improvements there should be interpreted as exploratory.

## Rebuild

From the repository root, first follow the [frozen mixture recipe](../text_data/README.md). The extension itself needs only Python 3.12.

```sh
.venv/bin/python -B lab/fonlume4/extension/build.py
.venv/bin/python -B lab/fonlume4/extension/test_extension.py -v
cmp lab/fonlume4/extension/manifest.json .local/v4/extension/manifest.json
```

The builder verifies both original files by SHA-256. In `.local/v4/extension/` it creates `train-extra.jsonl`, appends those bytes to the original training rows as `train.jsonl` and writes an exact copy of `dev.jsonl`. The resulting 7,550 training rows retain the [original source licenses](../text_data/README.md). Use `public/data/train.jsonl` to distribute only the 2,414 newly authored pairs.

## Construction

| Component | Bilingual contexts | Pairs | Exact copies |
|---|---:|---:|---:|
| [Formatting frames](messages.psv) | 64 | 1,024 | 256 |
| [Correction frames](reroutes.psv) | 56 | 1,344 | 336 |
| [Individual examples](situations.psv) | 33 groups | 46 | 20 |

Each formatting frame has eight variants per language, including a literal mention and an already formatted message. Each correction frame has two slots with three candidate values each and twelve variants per language. The generator uses deterministic hash-based choices. Some variants revise two facts in sequence, others retain genuine alternatives, earlier drafts and conditions. The task asks for an edited dictation draft. Spoken punctuation can be converted to symbols, while explicit references to the same words should survive.

The [manifest](manifest.json) records source hashes, vocabulary and length statistics. Each language has 1,207 inputs with 306 unchanged targets. The median input length is 18 normalized words in each language. The 95th percentiles are 28 in Portuguese and 27 in English. The 2,414 distinct inputs map to 2,287 distinct targets. Shared templates and topic families reduce the number of independent examples.

The builder compares SHA-256 digests against the original training inputs and both normalized sides of the development split. Neither check removed a row. A [separate blind audit](overlap-extra.json) found no raw, normalized or near match between the new pairs and 2,018 external editing cases. Near matches use Jaccard similarity of word four-grams at least 0.85. The full mixture shares an empty output string with one evaluation case, carried over from the original noise supervision. This audit does not address pretraining or paraphrases.

The project created the fictional scenarios with assistance from OpenAI Codex. The new pairs have no independent human ratings. Only the new material is licensed under Apache 2.0, copyright 2026 Davi Antonio de Oliveira.
