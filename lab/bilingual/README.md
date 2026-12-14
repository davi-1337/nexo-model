# Fonlume 3 Bilingual 102K

This recipe creates 102,400 same-language edits for Brazilian Portuguese and English and a strict validation split of 1,024 pairs. Each split has equal numbers of Portuguese and English rows. The original synthetic examples are dedicated under [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/). Generation is deterministic, uses no network or models and does not read external examples, user text or recordings.

## Reproduce the release

From the model repository root, use Python 3.12.16. The following steps need only the standard library.

```sh
P=.venv/bin/python
"$P" -B lab/bilingual/build_pairs.py
"$P" -B lab/bilingual/strict_dev.py
"$P" -B lab/bilingual/test_pairs.py
"$P" -B lab/bilingual/audit.py
```

All three generated files stay under `.local/v2/bilingual/`. Use `train.jsonl` for training and **`dev-strict.jsonl` for validation**. Retain `dev.jsonl` only to reproduce the original generation order. The release files are UTF-8 JSONL with a newline after the last record. The tests regenerate both splits in a temporary folder and compare the full SHA-256 digests. They also check seven replacements, schema failures, contact patterns, altered repairs, dropped conditions and lost negation.

| File | Rows | SHA-256 |
|---|---:|---|
| `train.jsonl` | 102,400 | `c846cb5b663518dc4547c1943de2ec2a49e46bed284fef32f1734a6aa276b8f0` |
| `dev-strict.jsonl` | 1,024 | `702dac176cbf27bc064b9b0aad23381386c5a1a68395ebe925f2e57e6e3628fc` |

Each record has six strings. Use `input` with an optional `lang` hint (`pt` or `en`) to predict `target`. Keep `family`, `origin` and `id` out of the prompt. Origin names the edit and the numeric ID suffix determines its position in the edit schedule. A prompt that includes either can leak the answer category. Row order is shuffled.

## Construction and audit

[Scenes](scenes.txt) specify 64 training situations and four validation situations, with a distinct action, four object phrases and one optional condition per language. The generator combines each situation with 30 sentence patterns and five agreement patterns. It draws an intended message before simulating one change. The 12,800 copy controls represent 12.5% of training. Other examples correct a date or time, quantity, name, false start, hesitation, opening filler, repeated phrase, agreement or punctuation. For instance, “Nós precisa lixar nove portas à tarde se a madeira estiver seca.” becomes “Nós precisamos lixar nove portas à tarde se a madeira estiver seca.”

Seed 17731 fixes generation, quantity spelling, timing, edit markers and shuffling. Validation uses separate situations, verbs and first names. Normalized input and target texts must both be new across rows. The first validation draft still had seven records close to training, mostly repeated time expressions. [The second pass](strict_dev.py) uses seed 17732 to resample them within their original language, family and edit category using shorter expressions. It leaves every training byte unchanged.

All 103,424 released rows passed the [structural audit](audit.py). Each side has 6 to 22 whitespace-separated words. Training inputs average 12.61 words and targets 10.99. The audit found 56,411 training targets with a situation-specific subordinate clause, 71,197 with a first name and 12,083 with a tracked negation. For explicit revisions, removing the old value and the marker must reproduce the complete target byte for byte. Other checks include the action, object, time, condition, name and numeric tokens. They cannot certify whether each sentence is natural or appropriate for a particular speaker.

## Optional overlap audit and local export

The historical comparison requires the prepared local [corpus](../corpus/) and [Clarity](../claritybench/) inputs, plus RapidFuzz from the project environment. It only reads external data after generation. It does not export examples, predictions or individual matches. Running the full audit writes `.local/v2/bilingual/audit.json` on success.

```sh
"$P" -B lab/bilingual/audit.py --exclusions
"$P" -B lab/bilingual/export.py --out .local/v2/hub3/bilingual
```

The comparison normalizes case, diacritics and punctuation on both inputs and targets. It found no exact match or shared ten-word sequence between splits, against Clarity, or against 67,385 earlier evaluation records. The additional RapidFuzz ratio threshold of 90 found no near matches between splits or against Clarity. We did not apply that fuzzy threshold to the larger historical pool. These checks cannot rule out paraphrases or similar scenarios.

The exporter verifies the recipe and data against the audit, copies training to `data/train.jsonl` and strict validation to `data/validation.jsonl`, then writes `manifest.json`. It leaves any data card, license and notice in the destination alone. No publishing or authentication is involved.

## Limits

The pair count measures generated variations. Sentence patterns, markers and time expressions recur across families. Some combinations sound mechanical. The quantity vocabulary is small. A correction marker is treated as unambiguous, and nearby repetition is assumed accidental. People can speak differently. The corpus does not cover live recognition errors, long prompts, audio, speaker variation or mixed-language dictation. No row received a human rating. Use independent speech and writing evaluations before drawing conclusions about user experience.
