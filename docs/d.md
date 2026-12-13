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
