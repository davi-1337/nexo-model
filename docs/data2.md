# The box is still wooden

> The box is wooden. It fits on the shelf. It has handles. Keep it out of the sun. Correction, it's metal.

I gave that transcript to two adapters on the same Mac. The first one wrote “The box is metal” and kept the three sentences that followed. The one trained on the larger set kept all three too. It also deleted the correction and left me with a wooden box.

You can check this yourself. Look for `v2-dev-08-1-0` in the outputs of the v1 and direct runs. This was synthetic text. Neither adapter heard a recording here.

That one sentence is why I kept incorrect answers alongside the references. I'd rather see that the original material survived a correction than find out that one model averaged a few fewer character edits.

## Where the examples came from

I wrote the scenarios as small groups of related utterances. Each line in [corpus2.py](../corpus2.py) holds a Portuguese, English and mixed version. They share an editing problem. Some versions use different objects or expressions to make the switch between languages work.

A pair of braces marks the intended detail and one wrong alternative. Take `{metal|wooden}`. Substituting each choice into the reference produces two grammatical descriptions of the box. The rest of the wording stays the same. Square brackets mark English inside a mixed utterance. The generator strips these annotations, expands the variants and writes offsets in Unicode code points. Never include the alternative, the foil or the category in the editor input.

| Synthetic text | Families | PT-BR | English | Mixed | Total |
|---|---:|---:|---:|---:|---:|
| Train | 38 | 192 | 192 | 192 | 576 |
| Development | 17 | 30 | 30 | 30 | 90 |
| Public benchmark | 19 | 34 | 34 | 34 | 102 |

The generator assigns whole families to splits before adding variants. A clean control, an explicit correction, its translation and its version with a leading hesitation cannot land on different sides. In training the generator also changes which member of a contrast is true for some clean messages. This discourages learning that one value is always wrong.

The 74 families expand into 768 distinct rows within each family's language variants after duplicate suppression. There are 768 corresponding incorrect outputs. Two unfinished training prompts in each language end in an ellipsis. Stripping ordinary terminal punctuation would add six duplicate examples, so the expansion skips them. All 768 rows passed the structural audit. These are original, machine-checked examples under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). There were no human speakers, annotators or adjudicators. The generator is Apache-2.0.

The maximum cross-split similarity across inputs and targets was 71.64 on a 0–100 scale using case-folded RapidFuzz ratio. The audit rejects a score of 90 or more. The unit tests also compare v2 inputs against the old generator. This catches many accidental duplicates. It cannot establish that a backbone has never seen a similar message. The public benchmark shares several transformations with training and was visible during development. Keep it separate from any blind test.

## Reading one row

Use `verbatim` as input. The first of two prefix targets copies the available text at a word boundary. The second carries the full intended result. The partial target gives no answer to a future correction. These word boundaries have no timestamps. The `revisions` field is empty and `audio` is null on synthetic rows.

A row identifies the scenario group, split, language spans, mode, source, rights and review status. `alternatives` and `required` contain the full intended sentence or paragraph. `forbidden` and `negatives` hold its deliberately corrupted counterpart. The optional `repairs` list records directly identifiable replacements, with explicit cues for two-step numeric edits. A delayed instruction can require a replacement that does not match the foil. In that case the reference carries the intended effect. These annotations do not establish an exhaustive claim graph.

For a new family, start from what has to survive. Highlight the difference between an instruction and a question. Mark the scope of conditions and the reason for a time change. If two different interpretations remain plausible, preserve the wording and set `review_required`. Try reading the wrong answer aloud. If it could also express the original intent, choose another foil. A second speaker should adjudicate the pair before it enters preference training.

## Reproducing the checks

Run from the model repository using the locked Python environment.

```sh
uv run --offline python corpus2.py
uv run --offline python -m unittest test_bench2
uv run --offline python bench2.py
```

The generator prints a SHA-256 digest for each JSONL file in `.local/v2`. The last command scores a verbatim copy against itself as the baseline. The paired difference is zero by construction. Its absolute distance from the references shows how much editing the copy still needs.

For model predictions, provide a JSON object keyed by every row ID. Each value must contain a string `text` and a boolean `review`. After running both editors on the development split, compare them directly.

```sh
uv run --offline python bench2.py .local/v2/direct-dev.json --baseline .local/v2/v1-dev.json --failures
```

The scorer reports mean character edit distance divided by reference length, absolute exact matches, edits to clean text, exact repairs and Review counts. Pairing retains all variants within a family in each of 5,000 bootstrap samples, seed 42. The interval spans the 2.5 and 97.5 percentiles of candidate minus baseline. Lower is better. The 17 development families are small, selected clusters with shared writing conventions.

An alarm asks for inspection. I compare question marks, negations, condition markers, hedges, unfinished clauses, numbers, identifiers and English spans against the intended output. A full lexical match to the incorrect reference is another alarm. On a repair I check the entire ordered token sequence. That strict rule can penalize legitimate paraphrases. Words outside the checklist can change without an alarm. The literal marker lists can also flag ‘no’ as a negation when it means ‘in the’ in Portuguese. Spelling out a percentage can trip the numeric check even if its value stays the same. I kept those false positives in this protocol. An unresolved ambiguous input counts as a missed Review even if the output matches the reference. A silent alarm means the system would show the result without flagging it. No text was inserted during scoring.

The 768 gold controls passed with their expected Review decisions. All 768 known incorrect outputs triggered an alarm. That's a regression test of the scorer on its own references. It says nothing about detection of unknown errors. Use the public benchmark only after freezing the candidate. Pass `--split bench --frozen` followed by the digest of the saved predictions to the scorer. That digest binds the reported predictions. The inference script separately checks the adapter before opening the benchmark.

## Did the learned gate help?

I froze the Swift editor source and ran all three policies on the same 102 public inputs. The first policy takes eligible edits with no learned filtering. The second allows only a smaller set of rules. The third uses the trained gate. The controls that compare training loss and quantization cannot answer this question by themselves.

| PT-BR / English / mixed, 34 each | Mean normalized distance | Exact matches |
|---|---|---|
| All eligible proposals | 0.1460 / 0.1224 / 0.1543 | 26 / 28 / 26 |
| Conservative rules | 0.1894 / 0.1889 / 0.1966 | 15 / 16 / 15 |
| Learned gate | 0.1460 / 0.1224 / 0.1543 | 26 / 28 / 26 |

The mean paired difference between the gate and taking all eligible proposals was zero in all three languages. Every resample gave zero too. I got the same tie on a separate local set with 60 synthetic messages in 12 other families. There is no evidence here for shipping the learned component. On the public set, the trained policy had seven alerts per language with no Review decisions. Read the flagged examples before interpreting those counts.

After exporting the local gate on macOS, run the frozen comparison from the repository root. The command checks the SHA-256 of the Swift source before compiling it. It prints digests of the newly produced prediction files too. Those files include runtime measurements that can vary.

```sh
uv run --offline python bench2.py --swift 830f69bcdee6aa14169716372fe5d20fdc82c559df0d46da5d413a4f11e5a203
```

## A separate speech probe

Whisper base on CPU heard “Six Flags Street” in one reading that mentioned “Six Flags St. Louis”. Recovering the place name from the transcript alone would require guessing. I kept that example apart from the clean messages.

The optional `fleurs_controls` function pairs three real Brazilian Portuguese recordings with final recognition hypotheses and references from [Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/pt_br), Conneau et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These are the first three WAV files in the training archive. The authors describe disjoint speakers across official splits. Nexo's audio comparisons used the development split. The data offers no independent way here to verify speaker identities.

Use the pinned training archive and train.tsv from that link. Pass their local paths, in that order, followed by the path to the [Nexo replay executable](https://github.com/davi-1337/nexo) supporting `--cpu --final-only`. The function verifies each WAV and the metadata, calls the local recognizer and creates `.local/v2/pt_controls.jsonl`. The single revision records the recognizer input, its model hash and the audio duration. The intended transcript stays separate. All three pairs were retained for inspection, zero entered the reported training runs. Keep these derivatives under their own attribution terms. No private audio or microphone history is required.

## Reading that informed these choices, 13 December 2026

* [Santos, STIL 2026](https://aclanthology.org/2026.stil-1.43/) compared hesitation annotations on 95 Brazilian interview turns. I kept some restarts, repetitions and unfinished thoughts distinct from optional fillers. This tiny synthetic collection does not reproduce those interviews.
* [CODI-CRAC 2026](https://aclanthology.org/2026.codi-1.5/) studied disfluency and uncertainty in Brazilian Portuguese. The editing test explicitly tracks tentative wording. A confidence score cannot stand in for a speaker's uncertainty.
* [Vamvas and Sennrich, BlackboxNLP 2021](https://aclanthology.org/2021.blackboxnlp-1.5/) discuss false positives and distribution mismatch in English–German translation tests. That is why I evaluate actual decodes and keep the deliberately wrong alternatives as controls.
* [FLEURS](https://simran-khanuja.github.io/assets/fleurs_slt.pdf) describes the speaker split, read speech and parallel transcripts. This source contributes no spontaneous repairs, whispering or conversational code switches to these measurements.
