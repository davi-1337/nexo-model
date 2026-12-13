# NexoCorpus · text editing pilot

**Version 3, 13 December 2026.** A local, reproducible supervised text corpus for Brazilian Portuguese, English and code-switching. It contains 999 training pairs. It has zero recordings, zero timestamped ASR revisions and zero independent human reviews of the new pairs. The [recipe](../lab/corpus/build.py) and [source manifest](../lab/corpus/sources.py) rebuild it from public text and original scenario cards. No dictation history, application logs, private tests or personal recordings enter this recipe.

## A correction needs an owner

| Training input | Reference |
| --- | --- |
| A capa usa fonte 18 e o footer usa 12. Keep it black. Corrige só o footer pra 14. | A capa usa fonte 18 e o footer usa 14. Keep it black. |
| Não, eu não disse que o teste falhou. Disse que ainda não terminou. | Não, eu não disse que o teste falhou. Disse que ainda não terminou. |
| The otter photo goes on page 6. Keep its caption. The map stays on 6. Correction, the photo goes on page 9. | The otter photo goes on page 9. Keep its caption. The map stays on 6. |
| A validação para quando o erro fica abaixo de 0,08, corrigindo, 0,06. | A validação para quando o erro fica abaixo de 0,06. |

These are generated training labels. An evaluation must compare predictions with the references and check which quantity changed.

## Build and verify

Run from the model repository root with Python 3.12, uv and curl. Install the repository environment first. The first build may download the 14 pinned public files. The script verifies SHA-256 before use, including previously cached files. It executes no downloaded code.

```sh
uv sync --locked
uv run --locked --offline python -B lab/corpus/build.py --fetch
uv run --locked --offline python -B lab/corpus/build.py
uv run --locked --offline python -B lab/corpus/test_corpus.py
(cd .local/v2/corpus && shasum -a 256 -c manifest.sha256)
```

The uv flag applies to Python dependency resolution. Only the explicit `--fetch` switch enables corpus downloads through curl. The second build and tests work with the verified cache. The build writes to `.local/v2/corpus/`. To compare builds independently, pass `--out .local/v2/corpus/rebuilt`. The [tests](../lab/corpus/test_corpus.py) verify the frozen default path and its manifest. A clean download with local source reuse disabled reproduced the five JSONL files, the list of reserved validation IDs, the manifest and its checksum byte for byte.

| File | Groups | PT-BR | English | Mixed | Total | Verbatim copies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train.jsonl | 282 | 374 | 374 | 251 | 999 | 354 |
| dev.jsonl | 24 | 36 | 36 | 36 | 108 | 60 |
| test.jsonl | 24 | 36 | 36 | 36 | 108 | 60 |
| barali-aux.jsonl | 34 | 0 | 1,275 | 0 | 1,275 | 722 |
| barali-dev.jsonl | 9 | 0 | 323 | 0 | 323 | 158 |

Use `train.jsonl` alone for the strict arm. The optional expanded arm adds `barali-aux.jsonl`, for 2,274 training pairs. The expanded arm shares fictional personas with the upstream public test. Treat that evaluation as diagnostic. The development pool combines the 108 original development rows and 323 filtered English examples if the experiment explicitly selects on both. Its 431 rows include 213 edits and 218 copy controls. Report the languages and the two sources separately. Freeze the candidate before model evaluation on `test.jsonl`. This file is visible to anyone with the recipe. It tests unseen scenarios under shared generation conventions. It cannot establish blind generalization.

## Provenance and allowed use

| Component | Included in strict training | Source and transformation | Terms |
| --- | ---: | --- | --- |
| Project scenarios | 753 | [80 original training families](../lab/corpus/cards.txt), plus 24 development and 24 test families. AI-assisted writing and deterministic local expansion. No human participants. | Original scenarios follow the project's [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) data convention. Code uses [Apache-2.0](../LICENSE). |
| Brazilian Portuguese prompts | 95 | [SemFence PT-BR Sentences, by SemFence (Gustavo Toledo)](https://huggingface.co/datasets/semfence/ptbr-sentences/tree/2cd0650752f35687d780ac08b0279a8c364e1a87). Only Common Voice sentence collector rows from train. The compilation supplies sentence selection and punctuation. This recipe adds copy controls, hesitations, restarts and missing terminal marks. | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) compilation, CC0 source sentences per row. Credit SemFence and the Mozilla Common Voice sentence collector. |
| Parallel read prompts | 111 | [Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd), [Conneau et al., 2022](https://arxiv.org/abs/2205.12446). Text column of official training metadata only, 28 PT-BR and 83 English. Same simulated disturbances as above. | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) on the FLEURS card. The prompts derive from FLORES-101. Retain upstream attribution. Distribute the recipe here and check source-text obligations separately before any derivative redistribution. |
| English editing | 40 | [Dictation Cleanup Dataset](https://github.com/AbhishekBarali/dictation-cleanup-dataset/tree/a587a62960bc40b24c717c2524d03062c9208ffa), copyright 2026 Abhishek Barali. Reconstructed, single-author examples from the training file. Retained input and target strings are unchanged. Added partitions and metadata. Both optional files also use this source. | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Preserve creator, link, license and change notice. The author withheld raw sessions. |

The public training sources permit adaptation under the indicated terms. Each row records the source-level license. Model, software and recording rights must be checked independently. No external training file, benchmark text, audio or adapted weights ship in this source directory. Keep the download cache and exports local. The names of the example personas are source keys and convey no verified speaker identity.

## How to read a row

Each line is UTF-8 JSON. Pass only `input` to the editor and compute supervision against `target`. The primary key is `id`. Track `source`, `source_id`, `origin`, `family`, `persona`, `split`, `rights`, `consent` and `review` for evaluation and attribution. The `lang` values are `pt`, `en` and `mixed`. The compatibility field `language` uses `pt-BR`. Offsets in `spans` are half-open Unicode code-point offsets in the input. The mode is natural. English spans in mixed rows are authored annotations. Some mark a borrowed word, others an entire clause.

The first entry in `prefixes` copies the available words. The last gives the completed pair. These prefix controls have no timing. Each `required` and `alternatives` field has one complete reference. The 312 simple training corrections each carry one foil under `forbidden` and `negatives`. Their `repairs` link old value, cue and replacement. Three additional training rows have two explicit numeric links. Delayed repairs use complete paired references. The labels provide no exhaustive fact graph or adjudicated preferences. Unresolved scope requires a verbatim output and `review_required=true`. Never provide gold metadata to the model.

## Limits

The strict training set has 642 distinct targets. Its median input length is 10 whitespace-separated words and the 95th percentile is 19. Most utterances are short and cleanly punctuated. The 251 mixed training pairs are synthetic. They cannot validate Brazilian-accented English, natural prosody, overlapping voices or real ASR errors. Upstream origin filters can miss language mixing and awkward wording. No independent native-speaker agreement was measured. The [audit and decision log](corpus-audit.md) explains the exclusions, copy baseline, overlap checks and next evidence needed.

The frozen training SHA-256 is `b5ac81daadc49d04f8c7f6a4e3130d33869dcff9c9ee4176d996ce80ddfe54b3`. The manifest SHA-256 is `9daf9c99a8f285b117adba32bdd0df1951c3fe41e7dee9392c29ac13268699b8`.
