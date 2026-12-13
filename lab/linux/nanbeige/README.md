# Nanbeige dictation LoRA on one CUDA device

This is a standalone experiment for the [pinned Nanbeige4.3-3B release](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12). The [publisher](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) marks it Apache-2.0. The base and its implementation stay separate from this directory's source files. The [configuration](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/blob/2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12/config.json) describes 22 physical blocks shared across two passes. The checkpoint includes 4,169,800,704 parameters counting embeddings and the output projection. The two weight files require 8,339,624,728 bytes. Keep extra room for the environment and checkpoints.

CUDA runs both the frozen language model and the new trainable projections in this experiment. The [mmBERT kit](../README.md) has a different training path. [Speech recognition](../cohere/README.md) has its own CUDA trainer and MLX evaluation.

## Run on an existing worker

Use a single already authorized GPU worker with native BF16, curl, GNU timeout and Python 3.11 or newer. The intended image is `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime`. Keep the image's CUDA build of PyTorch. The small [requirements file](requirements.txt) pins just the additional direct dependencies. The trainer operates from a working directory containing only the following project inputs.

```text
/workspace/train.py
/workspace/requirements.txt
/workspace/.local/v2/corpus/train.jsonl
/workspace/.local/v2/corpus/dev.jsonl
```

Use these two files from the [frozen corpus](../../../research/corpus-card.md). The script checks their SHA-256 digests and expected counts. No other split, personal recordings, account credentials, test results or repository history are needed.

```sh
cd /workspace
python -m pip install --no-cache-dir -r requirements.txt
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.is_bf16_supported())'
python -B train.py fetch --base /workspace/nanbeige
python -B train.py check --base /workspace/nanbeige
timeout --kill-after=10s 570s python -u -B train.py train --base /workspace/nanbeige --batch-size 16 --seconds 480
```

If the base is already present as regular files, skip the fetch. To fetch just the tokenizer, index, configuration and code, add `--small` to the fetch command. The small check never loads the weight files. It matches all 201 state names against the index on PyTorch's meta device and exercises the complete text preparation path.

The amount of work completed within the time budget depends on hardware and load. The trainer checks its time budget at batch boundaries and during validation. The external timeout bounds the training process separately. Package installation and fetching have their own duration. **Stopping a process does not end instance billing.** This program does not contact a provider, provision, stop or destroy machines.

## What is trained

* The script checks the SHA-256 of all nine small files and both weight shards. Before importing the two reviewed upstream Python modules it hashes their source bytes again, then executes those exact bytes in a private package. Only local files are passed to Transformers. Keep the dedicated environment free of optional backend packages such as VERL and FlashAttention. The selected path uses PyTorch SDPA with KV caching off.
* The [editor prompt](../../../v2edit/rewrite.py) is embedded for standalone use and compared with the local source when present. The model's own chat template runs with `enable_thinking=False`. Its empty thinking block belongs entirely to the masked prefix. Tokenizing the whole sequence prevents an extra space at the answer boundary. The script verifies exact decoding, the prefix boundary, and the final EOS on every example. The loss gathers only the preceding hidden states for answer tokens plus one EOS. Right padding and prompt tokens have no direct loss.
* There are 999 training examples with 16,274 supervised tokens and 108 development examples with 1,518 supervised tokens. The longest sequences have 187 and 105 tokens respectively. No truncation occurs. The model sees length-sorted batches shuffled once with seed 214. The smaller final batch runs last.
* Only `self_attn.q_proj` and `self_attn.v_proj` in physical blocks 18 through 21 receive adapters. Both passes reuse them. Rank 8 and alpha 16 give scale 2.0 and 425,984 trainable parameters in 16 float32 tensors. Base weights use BF16. AdamW runs one epoch at a constant 0.00008 learning rate with zero weight decay and gradient clipping at 1.0.
* Each validation computes mean negative log likelihood per supervised token over all development rows. The initial base loss remains separate. The best adapter minimizes this loss among completed validation passes. A lower loss alone cannot establish an improvement in dictation quality. Compare actual greedy generations against the unchanged base before adopting an adapter.

## Checkpoint, resume and recover

`--out` defaults to `.local/v2/nanbeige/lora`. A fresh run requires an empty output folder. The trainer saves every 128 examples and at the last batch. For a short run use `--limit 128` or `--limit 256`. Resume from the same directory with identical script, data, batch size, hardware and software.

```sh
cd /workspace
timeout --kill-after=10s 570s python -u -B train.py resume --base /workspace/nanbeige --batch-size 16 --seconds 480
cat .local/v2/nanbeige/lora/state.json
```

The state file atomically identifies a completed checkpoint, validates adapter and optimizer hashes, and records validation results. `complete` means all batches ran. If the time limit cuts short a validation, that checkpoint is available for recovery but has no new validation score. `steps.jsonl` is an append-only progress log. After an interrupted process, steps following the most recent checkpoint may appear again. Treat `state.json` as authoritative. Recovery uses the optimizer file from the same trusted run with PyTorch's weights-only loader.

For inference recover `state.json`, optionally `steps.jsonl`, and just `adapter_config.json` and `adapters.safetensors` under the numeric folder named by `best.seen`. Verify the SHA-256 of the weights against `best.sha256` from the trusted worker. A null best field means no adapter completed a validation. Keep optimizer files and the full base off the inference transfer.

## Load on the Mac

No tensor conversion is required. The matrices already follow mlx-lm's [input, rank] and [rank, output] conventions with keys ending in `.lora_a` and `.lora_b`. The following assumes a local copy of the same pinned base and the two recovered adapter files under the original numeric directory. Use the verified, unmodified base for a direct comparison. Quantization can change outputs.

```python
import hashlib
import json
from pathlib import Path

from mlx_lm import load

run = Path(".local/v2/nanbeige/lora")
state = json.loads((run / "state.json").read_text())
best = state["best"]
folder = run / str(best["seen"])
if hashlib.sha256((folder / "adapters.safetensors").read_bytes()).hexdigest() != best["sha256"]:
    raise ValueError("Adapter checksum mismatch")
model, tokenizer = load(
    ".local/v2/nanbeige/base",
    tokenizer_config={"trust_remote_code": False, "local_files_only": True},
    adapter_path=str(folder),
)
prefix = tokenizer.apply_chat_template(
    [
        {"role": "system", "content": state["identity"]["prompt"]},
        {"role": "user", "content": "Manda na quinta, corrigindo, na sexta."},
    ],
    add_generation_prompt=True,
    enable_thinking=False,
)
```

## Reproduce the local checks

From the nexo-model root, use the existing CPU environment and the project's MLX environment. The second command needs no network once the small files are available.

```sh
.local/v2/edit/env/bin/python -B lab/linux/nanbeige/train.py fetch --small
MLX_PYTHON="$PWD/.venv/bin/python" .local/v2/edit/env/bin/python -B lab/linux/nanbeige/test_train.py
```

All five local tests passed on Apple Silicon. A small randomly initialized five-block, two-pass model exercised sharded BF16 loading, gradients, loss equality with the upstream masked-label implementation, exact adapter recovery after 128 examples and native MLX loading. With a nonzero adapter the maximum absolute logit difference between PyTorch and MLX was 1.79 × 10⁻⁷. Independently, all 1,107 prompt token sequences matched between the training tokenizer and the Mac MLX tokenizer. These local checks used no pretrained shards and provide no estimate of full-model quality, GPU throughput or rental cost.

## A100 runs and extended schedule

The historical N1 trainer is available at [40e055c](https://github.com/davi-1337/nexo-model/blob/40e055c390f164f75b75907aa5d4eb7782bade2a/lab/linux/nanbeige/train.py). It ran with a batch size of 16. Use that script for its exact source fingerprint. N2 starts from the same upstream checkpoint in a new, empty output directory. Use the current script and run the following after the setup and fetch steps.

```sh
timeout 570 nenv/bin/python -u train.py train --base /workspace/nanbeige --extended --seconds 480 --batch-size 8
```

Use the Python environment from setup in place of `nenv` as needed. Pass `--extended` to resume as well. This mode uses three shuffled passes of 999 pairs and a constant learning rate of 0.0002. Checkpoint directory names count examples seen, including repeats. Read the lowest development loss in `state.json`. Validate the selected adapter checksum and configuration before replay. N2 completed 375 updates, and the minimum occurred at 2,566 presentations, step 321. Transfer only the safe tensor files, JSON metadata and numeric traces for inference. The release omits optimizer state.

See the [N1 log](../../../research/results/nanbeige-training.json), [N2 log](../../../research/results/nanbeige-n2-training.json) and [Mac instructions](../../../research/deployment-macos.md). The state files record precise batch sizes, model identities and script hashes. The original development splits and data extraction commands are in the [corpus card](../../../research/corpus-card.md).
