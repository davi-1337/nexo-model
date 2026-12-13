# What happened to the 30 chapters?

*13 December 2026. Model development report and local research card.*

I started with the [first experiment](report.md), including its worst result. The editor read “Até agora li 30 capítulos.” and told me I hadn't read those chapters yet. All it had to do was copy the sentence.

I checked what happened with the adapter turned off. Qwen2.5 wrote “You have read 30 chapters so far.” It had already changed the language and the speaker. Adding the adapter made it answer in Portuguese, then it flipped the meaning.

## Could one training template have caused it?

One family began with *Ainda faltam*, which means something is still missing. There were 54 examples of that family counting translations. I replaced them with another family already in training, keeping the positions, language, types of corruption, seed and number of updates fixed. Then I trained again.

| Intervention | Probability assigned to the first correct token | Greedy output |
|---|---:|---|
| Base alone | 2.08% | You have read 30 chapters so far. |
| Original adapter | 22.47% | Ainda não li 30 capítulos. |
| Quarter of the original LoRA scale | 86.91% | Até agora li 30 capítulos. |
| Replace the *Ainda faltam* family | 99.73% | Até agora li 30 capítulos. |
| Replace the unrelated chair family instead | 89.44% | Até agora li 30 capítulos. |

That last control changed my conclusion. Removing the chair examples also fixed the sentence. Both interventions increased the frequency of the same replacement family. The failure depends on the mix of training examples and adaptation strength. This experiment can't isolate one guilty phrase. The probability column measures the first token only. It isn't a confidence estimate for the message.

At scale 2.5 the original adapter still wrote “Tudo bem, até agora li 29 capítulos.” for a hesitation followed by a statement. The version without the *Ainda faltam* family also added that greeting. I kept both as failures.

## One input per editor

The [second corpus](data2.md) contains 576 training examples. The 90 development examples cover 17 other families. Within each language I report the mean of the minimum character Levenshtein distance divided by the length of the corresponding reference. Lower is better. Every row counts. The numbers below are distances, including punctuation. A different valid paraphrase can score poorly.

| System | PT-BR | English | Mixed | Exact / 90 | Silent alarms / 90 |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 1.5B | .3950 | .3550 | .4783 | 19 | 40 |
| Qwen3 1.7B | .2773 | .5494 | .2814 | 22 | 34 |
| Qwen3.5 0.8B text path | .3285 | .3124 | .3237 | 27 | 30 |
| SmolLM3 3B | .6459 | .3775 | .4316 | 18 | 38 |
| AgenticASR Refiner | .2791 | .1078 | .3111 | 39 | 26 |
| Nexo-1 v1 | .1465 | .1574 | .1606 | 54 | 19 |
| New direct rewrite | .1336 | .1377 | .1457 | 60 | 17 |
| Targeted rewrite | .1036 | .1982 | .1329 | 61 | 15 |
| Direct with source check | .2716 | .2317 | .2485 | 51 | 8 |
| Conservative proposals | .1325 | .1345 | .1365 | 45 | 9 |
| Every admissible proposal | .0313 | .0270 | .0303 | 84 | 0 |
| Learned proposal gate A | .0313 | .0270 | .0303 | 84 | 0 |

“Silent” means the output triggered an automated check and the editor didn't request Review. Some alarms are false positives. For example, the Portuguese contraction *no* also appears in the English negation list. Other meaning changes can pass. The scorer and the full [results with paired intervals](../results/development.csv) are public. No human judged these examples.

I used the same randomized input order, warm-up and greedy limit of 96 new tokens. The five untuned candidates share a two-example system prompt. The adapters use the shorter system prompt seen during training. The specialist measurement probes the local Refiner with that common baseline prompt. Its upstream pipeline uses a different prompt, chunking and entity handling. The results don't rank complete speech systems.

The Refiner matched 23 of 30 English references. I checked whether I could trust it as a local teacher. It agreed with the new direct adapter on 7 PT-BR, 18 English and 8 mixed messages. One English agreement was wrong. This was a development diagnostic. No development outputs entered training. I didn't distill those predictions or run DPO. The proposed preferences lack independent adjudication. The [research notes](research.md) describe the sources and limits of that decision.

## Two more training runs

I kept the base fixed at 1,543,714,304 parameters, MLX affine int4 in groups of 64. The last eight attention blocks got low-rank updates on the query and value projections. Both runs use seed 42, unpadded sequences shorter than 512 tokens, one example per microbatch, gradient accumulation over eight, norm cap one, Adam, scale 10, zero dropout and one 72-step epoch. Only assistant tokens through im_end receive loss. I selected the final checkpoint before looking at individual outputs.

| Run | Rank | Updated parameters | Learning rate | Training time | Peak MLX | Target tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 8 | 311,296 | .0001 | 55.29 s | 1.351 GB | 122.1 |
| Targeted | 16 | 622,592 | .00005 | 49.47 s | 1.361 GB | 134.6 |

The targeted recipe replaces 96 filler rows with 48 examples from risky categories and 48 clean counterparts. Polarity, uncertainty, questions, conditions, repetition and unfinished clauses were eligible. I changed rank, learning rate and sampling together. The second run measures the combined recipe. The local LoRA SHA-256 values were `08d63182f82165efcbe1a746a6ac6b4dcc91f8e1e8ee13393b18b10c339ab819` and `7222ace71040b946a820b6c4e53999cd78d18dd158efded5174e6b294274e21c`, respectively. Both were reloaded in new processes. Neither was fused.

![Sampled training loss for the two 72-step LoRA runs](../results/loss.svg)

Each point is the average of eight per-example assistant losses at a single optimizer update. Those batches differ across the two runs. The loss on the first nine development examples fell from .4006 to .0820 for direct and .0527 for targeted. English distance got worse with targeted training. On one English example the direct model dropped the last correction completely. Read [the box example](data2.md) to see it.

The direct model's change against v1 was −.0128 in PT-BR, −.0197 in English and −.0149 in mixed text. All three paired 95% intervals included zero. I resampled complete families 5,000 times within language, seed 42. This is one seed and a small synthetic sample. No gain in human acceptance time was measured.

## What if I only let it edit a span?

The first Swift implementation generates proposals before scoring them. A numeric correction requires matching unit shapes. An explicit late correction needs a unique earlier clause with matching words around the value. A quoted span or a competing reference can prevent an edit. The implementation supports a narrow set of operations. It doesn't parse arbitrary grammar.

For each proposal I measured three edit distances. Let s be the source, p the proposal and t the reference. I give the proposal a positive label when `d(s,p) + d(p,t) == d(s,t)`. That means the edit lies on a shortest path to the reference. It can still leave work unfinished. This label is only a text proxy.

I trained logistic regression with a fixed bias feature, binary cue and context indicators, 600 full-batch steps of gradient descent at .65 and L2 coefficient .002. At inference I require a logit of at least 1.4, choose the top eligible edit and repeat at most four times. The first version matched 70 of 90 development references. It often missed ordering cues. I added restart and ordering contrasts and changed the generator. That version matched 82. A further set of tightly scoped numeric contrasts brought the count to 84. The final gate used 639 original and augmented rows, 603 candidate edits and 479 positive labels. These supplemental examples in [contrast.py](../contrast.py) stay outside the public dataset.

The 134 coefficients are rounded symmetrically to int8 with one scale, then expanded for accumulation in Swift. The public source includes the generator only. A clean build reproduced the same generated source digest and all 90 float-versus-int8 drafts and decisions. The first compiled gate ran in roughly 2.7 ms per development input at the median. Those timings are for text only.

## I removed the classifier

The baseline called “all” takes the first structurally admissible edit and repeats. It keeps the checks for amounts, cues and conflicting targets. In the dev set the learned version and this baseline tied. I froze the generated Swift source at SHA-256 `830f69bcdee6aa14169716372fe5d20fdc82c559df0d46da5d413a4f11e5a203` and repeated the comparison. The public benchmark was visible when preparing the tools. The private holdout used fresh synthetic families held by a separate evaluator.

| Gate A | PT-BR | English | Mixed | Exact | Reviews | Silent alarms |
|---|---:|---:|---:|---:|---:|---:|
| Public, 19 families, 34 each | .1460 | .1224 | .1543 | 80/102 | 0 | 21 |
| Private A, 12 families, 20 each | .2458 | .1256 | .2568 | 38/60 | 13 | 8 |

The paired distance difference against “all” was zero in every language, with intervals [0, 0]. The public run missed all three required reviews. On private A it didn't get a single one of the 18 repairs exactly right. These outcomes block promotion.

## Could I at least catch the ambiguous cases?

I froze a second Swift module at `c512d5a5d9d7ca86eac6902d5de58fce4c36273b9f932f2e24d07fa987826d15`. It adds 19 trained coefficients for review decisions and a shared normalization rule for simple whole-number percentages. The second model sees indicators such as multiple prior quantities and a short correction without a named target. It trained on 664 examples including 88 new contrasts, 60 positives, with a zero-logit review threshold. It never sees an evaluation target. The normalizer runs with and without that model.

On a fresh private B sample of 93 texts, 31 per language across 18 families, exact matches remained at 61. PT-BR, English and mixed distances were .2661, .1745 and .2625. The new head asked for two extra reviews, from 10 to 12. Both caught genuine ambiguity according to the synthetic labels. It still missed four of the six required reviews. Silent alarms fell from 12 to 10. Once again the paired change in edit distance was exactly zero in all three languages.

These private checks are diagnostics, not publicly reproducible scores. Both holdouts were synthetic with no speakers or human reviewers. The next experiment should vary whether two possible targets share the same unit, hold the last clause fixed and test a source-linked detector on spontaneous, independently annotated recordings. Scaling this generator before collecting that evidence would mostly add correlated examples.

## Reproduce

Use the [quickstart](../README.md). The first gate is `.local/v2/portable/dizfio` and the review extension is `.local/v2/risk/Dizfio`. Both read one JSON string per line. Rebuilds use Swift and NumPy. All heavy experiments ran locally on an Apple M4 Pro with 24 GiB, macOS 26.7, Python 3.12, MLX 0.32.5 and MLX-LM 0.32.2. Swap remained at zero at the checks before and after the main study. No thermal warning was reported. We have no energy measurement, Windows or Linux validation.

To reproduce the larger sweep on Apple Silicon, use a fresh checkout. Allow roughly 6 GB for the model files and working space. The first two commands download the pinned candidates. Run one heavy job at a time.

```sh
make setup
HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=150 uv run --locked python fetch.py q3 q35 smol refiner
make fixtures train export dizfio
export HF_HUB_OFFLINE=1
uv run --offline python train2.py --name direct > .local/v2/direct.log
uv run --offline python train2.py --name targeted --recipe targeted --lr 0.00005 --rank 16 > .local/v2/targeted.log
for name in direct v1 q25 q3 q35 smol refiner targeted; do
  uv run --offline python evaluate2.py "$name" || exit 1
done
uv run --offline python results.py
uv run --offline python charts.py
```

The last two commands rewrite the public aggregate tables and diagrams. Timings will change. To resume a complete intermediate checkpoint use the same training arguments plus `--resume`. Preserve the original corpus, recipe and base. Do not resume a partial multi-file save. Restore the previous trusted checkpoint instead.

To run the training-mixture controls after the sweep:

```sh
uv run --offline python diagnose.py base
uv run --offline python diagnose.py export
uv run --offline python diagnose.py export --full
for group in train-07 train-01; do
  uv run --offline python diagnose.py "$group" --omit
  uv run --offline python diagnose.py "minus-$group"
done
uv run --offline python diagnose.py minus-train-07 --full
```

The adapter scale changes in memory only. See [pinned upstream revisions](../bases.json), [rights and annotation](data2.md), [source references](research.md) and [the original protocol](study2.md). The older Nexo-1 identifier refers to the public compatibility artifact. Neither candidate is an update to that model.
