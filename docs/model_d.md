---
license: apache-2.0
library_name: mlx
base_model: mlx-community/Qwen2.5-1.5B-Instruct-4bit
base_model_relation: adapter
language:
- en
tags:
- mlx
- lora
- text-editing
- dictation
- experimental
---

# DizFIO D

**Experimental English text editor for MLX on Apple Silicon.** This repository contains the D adapter only. Keep the original transcript and review every change. Do not use this checkpoint for automatic insertion. It can delete content, change a speaker's meaning or return nothing. It cannot recognize audio or run in Nexo's native editor.

I trained it to clean up dictated text. Two local examples show how unevenly it follows corrections and formatting.

| Transcript | Actual output |
|---|---|
| I ordered five chairs, sorry, seven chairs. | I ordered seven chairs. |
| Send the note on Thursday. New line. Include the plan. | Send the note on Thursday. Include the plan. |

It fixed the number. In the second message it removed the spoken command and missed the requested line break.

## External evaluation

**DizFIO D was tested on Dictation Cleanup.** The other runs below used earlier experimental editors. All scores are local measurements. None establishes a global ranking.

| Benchmark | What ran | Result |
|---|---|---|
| [Dictation Cleanup](https://github.com/AbhishekBarali/dictation-cleanup-dataset/blob/a587a62960bc40b24c717c2524d03062c9208ffa/SCORING.md) | D, all 374 public English inputs, upstream grader | Preserved **136/184** clean inputs (73.9%), made **38/190** required edits (20.0%) and triggered **65/374** damage flags (17.4%). The released flow-ft outputs scored 164, 90 and 36 respectively. |
| [AASR-Bench](https://huggingface.co/datasets/Andrew0425/AASR-Bench/tree/802577d4ee1424653b0152e9e37b7b4a1fa5efbf) | B and C on all 917 supplied oral texts. Whisper Base + B on 40 English clips. | Each editor exactly matched 54/407 English and 76/510 Chinese targets. Audio yielded 2/40 exact matches. No official rubric score. |
| [Tarsila-ASR](https://huggingface.co/datasets/nilc-nlp/TARSILA-ASR/tree/2785788cf674adc35caf83c297942dab3592a1b8) | Whisper Small Q5_1 + B, first 100 NURC-SP clips | 295 errors in 1,915 words (15.405% pooled WER), the same as raw ASR. Rescoring the authors’ large3-ft-75k predictions on those clips yielded 100 errors. |
| [GSR-Bench](https://arxiv.org/abs/2610.41292) | No run | I could not verify a downloadable release of the authors’ speech evaluation suite. |

The grader flags damage when an output removes a word that both input and reference retain. D got 26 more edits right than C while triggering 61 more damage flags. Two nonempty inputs became empty. One output hit the token limit. All remain in the counts. D used a subset of the upstream training pairs. Earlier experiments on this public test informed its design. Use manual review.

[Reproduction, paired uncertainty, length bands and comparison systems](https://github.com/davi-1337/nexo-model/blob/52b180153c7ff0adfd4d30ae305e4a7851d61988/external/README.md)

## What the file contains

The 2,493,845-byte MLX LoRA has 622,592 parameters. The [base](https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit/tree/8b403126fc14f14cfc99bb4cfa72ecbc129ea677) is the 4-bit, group-64 conversion of [Qwen2.5 1.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). Keep the supplied base revision and tokenizer together. The adapter updates the last eight blocks' attention query and value projections with rank 16, scale 10 and no dropout. No base weights or optimizer states are included. This format requires MLX-LM and is incompatible with a standard PEFT loader.

The weight SHA-256 is `52f33f3bda3eafc814cb70582c33f5a9c99a6549817c055a2acd2cddc561559b`.

## Reproduce the local probe

I tested Python 3.12, MLX 0.32.5 and MLX-LM 0.32.2 on a 24 GiB M4 Pro. Choose the full commit ID from this repository's Files and versions tab. Download the model files once, verify them, then use the local paths offline.

```sh
git clone https://github.com/davi-1337/nexo-model
cd nexo-model
git checkout 52b180153c7ff0adfd4d30ae305e4a7851d61988
make setup
uv run hf download davia1337/DizFIO --revision <commit> --local-dir .local/d-hub
(cd .local/d-hub && shasum -a 256 -c SHA256SUMS)
```

Replace `<commit>` before running. To reproduce the first example, run this command from the source root.

```sh
HF_HUB_OFFLINE=1 uv run --locked --offline python - <<'PY'
from train_d import BASE, load, prefix
from mlx_lm import generate

model, tok = load(str(BASE), adapter_path=".local/d-hub")
text = "I ordered five chairs, sorry, seven chairs."
print(generate(model, tok, prompt=prefix(tok, text), max_tokens=96, verbose=False).strip())
PY
```

The probe uses greedy decoding and a 96-token limit. The benchmark used greedy batched decoding with the larger of 384 tokens or the prompt length plus 128. Both use the same fixed system instruction and trim surrounding whitespace. See [training, limits, hardware and exact predictions digest](https://github.com/davi-1337/nexo-model/blob/52b180153c7ff0adfd4d30ae305e4a7851d61988/docs/d.md).

## Training and attribution

[Dictation Cleanup Dataset](https://github.com/AbhishekBarali/dictation-cleanup-dataset/tree/a587a62960bc40b24c717c2524d03062c9208ffa), copyright 2026 Abhishek Barali, is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I partitioned the training pairs by persona, filtered long pairs, converted the remaining examples to chat tokens and fitted the adapter on answer tokens. No dataset rows are bundled. Some persona labels recur across training and testing. The public test has 374 examples and excludes unreleased cases. English text results do not establish performance for other languages or live dictation.

The single pass used 1,978 eligible training examples. I chose the lowest loss on 96 validation examples from separate training-set personas. Validation loss fell from 0.55271 to 0.22266 at the final checkpoint. The editor still failed 152 required edits. The [source](https://github.com/davi-1337/nexo-model/tree/52b180153c7ff0adfd4d30ae305e4a7851d61988) includes the earlier B and C experiments separately. This release does not replace Nexo-1.

The original adapter is distributed under Apache-2.0. The base model and training data retain their respective licenses. See LICENSE and NOTICE.
