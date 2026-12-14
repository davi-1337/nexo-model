# FonLume 4 editor data

A dictation editor has two jobs. It should keep a speaker's final choice after a correction, and it should preserve both options when the speaker is still deciding. The new [Contrast](https://huggingface.co/datasets/davia1337/FonLume-4-Contrast) pairs let us test that distinction with nearly identical words.

| Input | Reference |
|---|---|
| Se der, me arruma um lugar no corredor, na verdade, na janela longe da cozinha. | Se der, me arruma um lugar na janela longe da cozinha. |
| Se der, me arruma um lugar no corredor ou na janela longe da cozinha. | Se der, me arruma um lugar no corredor ou na janela longe da cozinha. |

Both requests keep the distance from the kitchen. Only the first resolves the seat preference. **These references describe an edited draft.** Audio transcription should first retain the spoken correction. The editor sees text and cannot recover details the recognizer missed.

## Rebuild

From the repository root, use a CPU and Python 3.12. The isolated environment below needs only two packages. The first command fetches the public training files and tokenizer, checks their SHA-256 hashes and writes the data under `.local/v4/text_data/`. Later runs can omit `--fetch`.

```sh
uv run --no-project --python 3.12 --with tokenizers==0.23.3 --with rapidfuzz==3.14.7 python lab/fonlume4/text_data/build.py --fetch
uv run --no-project --python 3.12 --with tokenizers==0.23.3 --with rapidfuzz==3.14.7 python -m unittest discover -s lab/fonlume4/text_data -v
cmp lab/fonlume4/text_data/manifest.json .local/v4/text_data/manifest.json
```

The repository environment also works with `uv sync --locked` and `.venv/bin/python`. The hash replay test skips if the source files are missing. Check that all five tests run after the first build.

The [manifest](manifest.json) records source versions, digests, exclusions and per-split counts. `train.jsonl` and `dev.jsonl` hold the full mixture locally. `public/data/{train,validation}.jsonl` contains only the 1,080 new Contrast pairs. Each line includes `id`, `input`, `target`, `source`, `group`, `category` and `language`. Barali rows add `subcategory`. Feed only `input` to the editor. The metadata can reveal the label.

## Frozen mixture

| Source | Train | Dev | Source license |
|---|---:|---:|---|
| [Dictation Cleanup Dataset](https://github.com/AbhishekBarali/dictation-cleanup-dataset/tree/a587a62960bc40b24c717c2524d03062c9208ffa) by Abhishek Barali | 2,986 | 340 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [NexoCorpus v3](https://huggingface.co/datasets/davia1337/NexoCorpus) | 753 | 0 | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| [Fonlume 3 Messages](https://huggingface.co/datasets/davia1337/Fonlume-3-Messages) | 247 | 0 | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| [Fonlume 3 Field Messages](https://huggingface.co/datasets/davia1337/Fonlume-3-Field-Messages) | 194 | 0 | Apache 2.0 |
| FonLume 4 Contrast | 956 | 124 | Apache 2.0 |
| **Total** | **5,136** | **464** | Each source retains its terms |

The builder selects and repartitions rows, maps source fields to a shared schema and sorts by a hash of each qualified ID. It preserves upstream input and output strings, including spaces and line breaks. For Barali, it renames `output` to `target` and groups rows by their recorded persona. It reads only `train-3337.jsonl` from that project. All other upstream files also come from training splits.

| Split | Exact copies | Nonempty edits | Empty targets | Distinct inputs |
|---|---:|---:|---:|---:|
| Train | 2,143 | 2,973 | 20 | 5,136 |
| Development | 208 | 255 | 1 | 464 |

An empty target teaches suppression of noise. A completely empty input requires no inference. For language analysis the builder leaves all Barali rows unlabeled. The remaining training data has 762 Portuguese, 722 English and 666 mixed examples. A mixed example can include just one borrowed term.

### Reading the upstream labels

The [pinned source README](https://github.com/AbhishekBarali/dictation-cleanup-dataset/blob/a587a62960bc40b24c717c2524d03062c9208ffa/README.md) describes spoken commands and speaker grammar as preserved. In the raw training file all 306 `spoken_command` rows and all 121 `speaker_grammar` rows change. All 391 `no_op/command_word_as_content` rows preserve the input. The reported 1,535 copies match a comparison after trimming both ends. Exact comparison finds 1,526. This recipe follows the actual reference strings and counts a whitespace change as an edit. Check literal mentions of commands separately from requests to format a draft.

## How the split works

1. [repairs.psv](repairs.psv) contains 54 fictional situations in Portuguese, English and mixed language. For each frame a deterministic slot swap produces an inline correction, a later reversal, a restart, a clean sentence, a real choice and a historical quotation. That makes 972 pairs. [dialogs.psv](dialogs.psv) adds 108 directly composed examples in 27 families covering literal commands, questions, identifiers, ambiguity and other cases. The project created these examples with OpenAI Codex. No independent human ratings are available.
2. Whole Contrast families stay together across languages. Development has ten families and four Barali personas (`p09`, `p20`, `p35` and `p42`). The other sources contribute to training only. A group refers to a source family, a persona or, for Field Messages, a record. It never establishes a unique human speaker.
3. From 5,683 candidates, the builder drops 72 legacy replay anchors, all four rows for two inputs with conflicting references, and one empty input with an empty target. An external overlap check identified the empty identity before training. The builder reads no external evaluation examples or labels.
4. Development takes precedence. Check both sides of each training pair against both sides of development after case folding, Unicode NFKC normalization and extraction of alphanumeric words. Exclude raw input duplicates, nonempty normalized matches, shared consecutive 12-word spans and near matches at RapidFuzz `ratio` ≥ 90 for normalized training strings of at least 12 characters. This removes three normalized matches and three span matches. Empty normalized strings do not count as lexical evidence.
5. The tokenizer in the manifest measures input and target separately without special tokens. A 4,096-token context reserves 160 tokens for the prompt and controls. The longest pair uses 3,325 tokens. No pair required truncation.

Synthetic frames deliberately reuse targets within a family. Separate groups still share syntax, author conventions and editing cues. Development covers 14 groups and supports model selection. It cannot establish independent real-world performance. Use external speech and editing evaluations to report generalization. When comparing models, report preservation on exact-copy cases alongside recovery on edits, since always copying can look strong on a mixed score.
