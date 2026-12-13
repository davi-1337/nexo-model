# DizFIO D · learning from dictation pairs

[C](cleanup.md) could edit only when one of its proposals fit. It correctly edited 12 of 190 messages that required changes on the public dictation test. I wanted to measure what happened when I trained an editor to produce the full answer instead. The risk is that it can now change any word.

This is a separate local research run. It does not update [Nexo-1](model.md), install anything in the app or authorize automatic insertion. No adapter, user recording or upstream prediction file is in the repository.

## Protocol

I used the same [Abhishek Barali training set](https://github.com/AbhishekBarali/dictation-cleanup-dataset/tree/a587a62960bc40b24c717c2524d03062c9208ffa) and persona split as C. Copyright 2026 Abhishek Barali, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I converted the original pairs to chat tokens, applied a length filter and trained on the answer tokens including the end marker. Inference got only the transcript and one fixed system instruction. I knew C's aggregate test score before starting, so this is a follow-up on an existing public test.

- Training began with 2,714 messages. The 256-token limit on prompt and answer together and an end-marker check left 1,978 messages. Of the 623 validation messages, 469 were eligible. I shuffled and used a fixed sample of 96 for checkpoint selection. This favors shorter messages, a limitation on the public test's long dictations.
- The [training code](../train_d.py) starts from the [pinned 4-bit Qwen2.5 1.5B Instruct conversion](https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit/tree/8b403126fc14f14cfc99bb4cfa72ecbc129ea677), Apache-2.0. It updates 622,592 rank-16 LoRA parameters on the query and value projections of the last eight blocks. Scale 10, no dropout, Adam at 0.00008, gradient norm clipped to one, seed 176. Each message has equal weight in a batch.
- The first six updates use one message each. I then group by token count, shuffle the groups and run up to 329 batches of at most six. The checkpoint with lowest mean validation loss wins. Validate every 80 grouped updates and at the end. Stop after two consecutive checks without improvement.
- [Decoding](../predict_d.py) is greedy in MLX-LM 0.32.2, with up to twelve simultaneous completions. Each output gets at least 384 tokens or the prompt length plus 128, whichever is larger. I count cap hits, trim surrounding whitespace and keep all outputs in the score. The [upstream grader](https://github.com/AbhishekBarali/dictation-cleanup-dataset/blob/a587a62960bc40b24c717c2524d03062c9208ffa/SCORING.md) measures unchanged inputs, successful edits and damage separately. Its public 374 rows differ from the paper's larger test.

## Reproduce

Use a fresh checkout on Apple Silicon. Run `make setup`, then follow the [C reproduction steps](cleanup.md) including `external/evaluate.py text --candidate cleanup.py`. These download the training set, public tests, grader and peer outputs. The following commands run offline. Avoid simultaneous GPU jobs.

```sh
export HF_HUB_OFFLINE=1
uv run --locked --offline python -m unittest test_train_d
uv run --locked --offline python -u train_d.py train
weight=$(shasum -a 256 .local/d/adapters.safetensors | cut -d' ' -f1)
uv run --locked --offline python -u predict_d.py heldout "$weight"
output=$(shasum -a 256 .local/d/heldout.jsonl | cut -d' ' -f1)
uv run --locked --offline python -m external.compare --predictions .local/d/heldout.jsonl --frozen "$output"
```

Training refuses to overwrite `.local/d`. The saved `best.json` records the selected step and weight digest. Check these and the output digest against the run below before calling a rerun identical. MLX kernels and batched decoding can vary with hardware and software. The local JSONL contains IDs and generated text. Keep that file out of Git.

## Run on 13 December 2026

On a 24 GiB M4 Pro with macOS 26.7, Python 3.12, MLX 0.32.5 and MLX-LM 0.32.2, the pilot took 1.465 seconds for six single-message updates. At that rate the training pass alone would take about 483 seconds. Grouping messages by length helped. The whole training command took 354 seconds, including loading and validation. The selected adapter file is 2,493,845 bytes.

| Grouped updates | Validation loss |
|---:|---:|
| Base model | 0.55271 |
| 80 | 0.29108 |
| 160 | 0.25656 |
| 240 | 0.23652 |
| 320 | 0.22309 |
| 329 | 0.22266 |

The final checkpoint had the lowest loss. Its SHA-256 is `52f33f3bda3eafc814cb70582c33f5a9c99a6549817c055a2acd2cddc561559b`. This metric scores the next token given the correct prefix. It cannot show how much of a message survives free generation.

The logged training peak in MLX was 4.05 GB. System swap rose from zero to 6,106 MiB at one check during validation and measured 3,289 MiB after exit. System memory free at sampled checks during training ranged from 26% to 43%. The laptop battery went from 97% to 91%. These are whole-machine readings. Other applications remained open. macOS reported no recorded thermal or performance warnings. A second heavy task should wait until the first finishes.

## How independent is the test?

The [overlap check](../external/README.md) covers the full training and validation pools, including pairs that D skipped. It found no exact nonempty matches and no nonempty fuzzy matches at the 90% threshold, comparing input with input and reference with reference. The test shares 34 persona labels with the training pool and nine with validation. The messages are authored examples. The scores cannot establish how well the editor works for unfamiliar real speakers.

I kept the [predeclared length groups](../external/README.md#length-check-before-testing-a-generative-editor). The longest group combines the 52 messages marked 500-plus and the four marked 800-plus. I used the released predictions for flow-ft as a comparison. They were scored locally with the same program. I did not run that model on this machine.

## Public test result

| System | Preserved /184 | Correct edits /190 | Damage flags /374 |
|---|---:|---:|---:|
| Copy | 184 | 0 | 0 |
| DizFIO C | 179 | 12 | 4 |
| DizFIO D | 136 | 38 | 65 |
| flow-ft, supplied outputs | 164 | 90 | 36 |

D got 26 more edits right than C. It also changed 43 additional clean messages and triggered 61 more damage flags. The observed gain in editing was 13.68 percentage points, with a 95% paired bootstrap interval from 5.62 to 20.37. Preservation fell by 23.37 points, with an interval from −30.91 to −17.13. The [comparison](../external/compare.py) samples whole personas with replacement 10,000 times. Damage flags come from the upstream heuristic. D trailed flow-ft on all three measures. **D stays out of the app.**

| Words | Preserved | Correct edits | Damage flags |
|---|---:|---:|---:|
| Under 50 | 59/73 | 26/80 | 15/153 |
| 50–199 | 25/40 | 5/40 | 25/80 |
| 200–499 | 31/45 | 5/40 | 14/85 |
| 500 or more | 21/26 | 2/30 | 11/56 |

Three outputs were empty, including two for nonempty inputs. One output hit the generation cap. All remain in the table. That limit alone cannot explain the 28 missed edits in the longest group. Short-context training is one possible cause. We did not isolate it in this run.

The 374 predictions took 201.4 seconds after model loading. MLX reported 91,702 prompt tokens, 70,001 generated tokens, 551.6 generated tokens per second across the batch and a peak of 3.09 GB. The local JSONL SHA-256 is `6a4d2cea01d71dcebafecd59d73f49b9d54eb74a0c0ffd455a2d961b6ef5f534`.

## Research packaging

The [model card](model_d.md) describes the D adapter. It includes the public score for this checkpoint and identifies which other measurements used B or C. The B and C experiments remain reproducible from their respective source. They are absent from this adapter.

To check the [released adapter](https://huggingface.co/davia1337/DizFIO/tree/c822f6cb0f95de2dd76b9c5321e0188fd445808d) without retraining, start in a fresh source checkout. The first two commands download dependencies, the base and the exact adapter revision. The final commands check the files and load the model offline.

```sh
make setup
uv run hf download davia1337/DizFIO --revision c822f6cb0f95de2dd76b9c5321e0188fd445808d --local-dir .local/download-d
mkdir .local/check-d
cp .local/download-d/{LICENSE,NOTICE,README.md,adapter_config.json,adapters.safetensors,manifest.json,probe.json,SHA256SUMS} .local/check-d/
HF_HUB_OFFLINE=1 uv run --locked --offline python release_d.py --folder .local/check-d --smoke
```

To stage this exact checkpoint after training, run the following from the source root with the pinned base in `.local/q25`. The command checks the learned weights against the published experiment. It stops if a fresh training run yields different bytes. It also refuses to replace an existing directory.

```sh
HF_HUB_OFFLINE=1 uv run --locked --offline python release_d.py --build --smoke
(cd .local/d-hub && shasum -a 256 -c SHA256SUMS)
```

For an existing bundle use `release_d.py --folder PATH --smoke` without `--build`. The folder must contain only the eight files listed by the release script. If using a Hub download with a local cache directory, copy just the seven files named by `SHA256SUMS` and the checksum file to a clean folder first. The verifier checks the base, tokenizer, adapter, card, provenance and license files and repeats three short inputs offline. A successful check includes reproducing the missed line break. It establishes artifact identity and repeatable behavior on these probes only.
