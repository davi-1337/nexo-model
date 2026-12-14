# Fonlume clarity pilot

[Protocol](PROTOCOL.md) · [Preflight receipt](preflight.json) · [Development cases](dev.cards)

This offline pilot compares how editors handle dictated messages and AI prompts. Its references, wording alternatives and scoring rules were written independently of editor implementations. The scorer reads JSONL files and runs on a CPU. There is no microphone, speech recognizer, model inference or external judge in the benchmark.

| Split | Families | PT-BR | English | Mixed | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 3 | 3 | 3 | 3 | 9 |
| Test | 21 | 21 | 21 | 21 | 63 |

There are 36 test messages and 27 prompts. Fifteen exceed 96 tokens in both the local Qwen3 and Nanbeige tokenizers. Counts exclude chat formatting. The longest input uses 193 Qwen3 tokens or 206 Nanbeige tokens. All 72 examples are original synthetic text dedicated under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). They contain fictional situations. The repository license covers code.

## Start with development

Use Python 3.12 in the locked project environment. From the nexo-model root, run the following commands. The scorer needs RapidFuzz. Full preflight also uses Tokenizers and the verified local data cache.

```sh
uv sync --locked
B=lab/claritybench/benchmark.py
.venv/bin/python -B lab/claritybench/test_benchmark.py
.venv/bin/python -B "$B" export --split dev --out .local/clarity-dev.jsonl
.venv/bin/python -B "$B" score --split dev --predictions copy --out .local/clarity-copy.json
```

An exported development row looks like this.

```json
{"id":"cb1-1e437ee6fa7954","lang":"mixed","input":"Leva as tigelas pro quiosque roxo, pera, pro laranja, mas wait for Dina to check the batch."}
```

A valid edited response could look like this.

```json
{"id":"cb1-1e437ee6fa7954","text":"Leva as tigelas pro quiosque laranja, mas wait for Dina to check the batch.","review":false}
```

Give each editor only the input string. Use the row ID to join its response. Keep the language label for analysis. Emit exactly one response per ID, even on failure. Include `review` when the implementation explicitly asks for review. Omission means no review. Optional `ms` is a nonnegative measured duration in milliseconds. Document whether timing includes loading, prefill and fallback. An empty string counts as a missing response. Malformed records or duplicate IDs stop evaluation. Reordering rows is fine.

## Freeze and compare

Keep implementers away from the test cards and all test reports before freezing the candidates. The source files remain readable locally. The CLI guard prevents unintended test runs and records artifact drift. It cannot enforce secrecy for an operator with file access.

The preflight compared inputs and references against 66,846 previously reserved records plus 3,929 public examples from earlier training and evaluation files. The check found no forbidden overlaps across scenario families or with that pool. Private examples were excluded from the audit. The source hash and algorithm are in [audit.py](audit.py). The check reuses the [frozen corpus cache](../../research/corpus-card.md) and local copies of `.local/q3/tokenizer.json` and `.local/v2/nanbeige/base/tokenizer.json`. The exact expected SHA-256 values appear in the receipt. It loads neither model's weights.

```sh
.venv/bin/python -B lab/claritybench/audit.py
cmp lab/claritybench/.local/audit.json lab/claritybench/preflight.json
.venv/bin/python -B "$B" freeze --name comparison-1 \
  --artifact "$NEW_EDITOR" --artifact "$OLD_EDITOR" --artifact "$N2_ADAPTER"
.venv/bin/python -B "$B" export --split test --out .local/clarity-test.jsonl
```

Use stable files for the artifact arguments. Include any prompt, settings or runner file that affects predictions. Save the immutable files for the duration of the evaluation. The local freeze contains absolute file paths and stays out of source control. The test export checks these hashes again. Never change a candidate after seeing its test outputs and describe that comparison as blind.

Run each editor on the same exported input offline. Save JSONL outputs from the new editor, previous default and N2 separately. Evaluate each against literal copying and then against each other.

```sh
for candidate in new previous n2; do
  .venv/bin/python -B "$B" score --split test \
    --predictions ".local/$candidate.jsonl" --against copy \
    --out ".local/$candidate-vs-copy.json"
done
.venv/bin/python -B "$B" score --split test \
  --predictions .local/new.jsonl --against .local/previous.jsonl \
  --out .local/new-vs-previous.json
```

## Interpret the scores

* `matched / claims` counts required facts and relations, including conditions, owners, numbers and markers of uncertainty. There are 307 checks on the test set. `complete` counts rows matching all required claims. `joint` also requires that none of the annotated superseded values occur. A missing requirement and a retained old value are reported separately.
* `scattered_cases` counts multi-topic inputs. `grouped` counts outputs where all landmarks are present and each subject forms a single run. Either subject may come first. `grouped_with_claims` additionally requires the joint pass. Check these together with `disfluent_rows`, `unchanged_clean`, `review_with_claims` and `unnecessary_review`.
* `exact` and `cer` compare to one possible written answer after trimming outer whitespace. They are secondary. The paired difference compares the candidate joint-pass rate with the baseline using a 95% family bootstrap interval. The 21 families form the independent resampling units. Translations are correlated.
* In the cards, semicolons separate claims, slashes separate wording alternatives, and a plus joins facts that must occur within 16 normalized words. The greater-than sign connects an owner to an associated value in either order without another annotated owner or value intervening. Normalization ignores case, diacritics and ordinary punctuation. Decimal boundaries remain explicit. The reports list any unmatched requirements and retired terms.
* Local checks accept valid development paraphrases and reject missing conditions, swapped owners, superseded details and unrelated text. A separate deletion test removes one fact anchor at a time for each of the 307 test claims. Those constructed negatives test the mechanics of the rules. They do not measure the proportion of real editing errors caught.

A literal copy can keep every required claim and still leave a correction or a tangled topic order unresolved. An exact match can mishandle an ambiguity unless the app requests clarification. Rule matches can miss a novel paraphrase, accept an invented clause or flag an old value explicitly denied by the speaker. Inspect failures before making claims about language quality. No human judgments or measured time to acceptance are available.
