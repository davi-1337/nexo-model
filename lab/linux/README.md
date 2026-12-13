# Linux kit for the Fonlume 2 text editor

This kit runs [v2edit.train](../../v2edit/train.py) on a single existing Linux host. **Only the frozen mmBERT encoder uses CUDA.** Encoding runs once per active utterance per preparation pass. The feature tensors move back to CPU. Both rankers, their optimizers and reward computations stay on CPU. The separate speech-recognition experiments use MLX on Apple Silicon. This kit neither trains the ASR model nor estimates a speedup for it.

## Prepare an existing machine

Use a clean checkout on x86-64 Linux with glibc 2.28 or later, Bash, curl and [uv](https://docs.astral.sh/uv/getting-started/installation/). Run all commands from the repository root. The scripts do not provision machines, submit jobs or upload anything. Use only public code and licensed assets on remote hardware. Keep the repository owner's local directory, access credentials, recordings, private evaluations and logs off a shared server.

[PyTorch 2.15.0](https://docs.pytorch.org/get-started/) and the direct versions in [requirements.txt](../../v2edit/requirements.txt) are pinned. The [CPU](cpu.txt) and [CUDA 13.2](cuda.txt) dependency files include hashes and separate PyTorch wheels. The CUDA 13.0 index failed to resolve the required torch version on this target. The 13.2 index resolved it. Check the [NVIDIA compatibility table](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) and device support before choosing a host. The minimum driver family for CUDA 13.x minor-version compatibility is 580, with feature limitations. The doctor checks the runtime and executes a matrix multiplication. It fails when CUDA is requested but unavailable.

```sh
device=cuda
lab/linux/kit.sh "$device" setup
lab/linux/kit.sh "$device" doctor
lab/linux/kit.sh "$device" fetch
.local/v2/linux/"$device"/bin/python -B lab/corpus/test_corpus.py
lab/linux/kit.sh "$device" start trial214 --seed 214
lab/linux/kit.sh "$device" check trial214
```

Set `device=cpu` for the CPU build. Setup creates a dedicated Python 3.12.16 environment in `.local/v2/linux/<device>` and synchronizes only that environment. It leaves the Mac environment untouched. The [uv PyTorch backend](https://docs.astral.sh/uv/guides/integration/pytorch/) selects the appropriate wheel index. The lock generation commands are in the first two lines of each dependency file. Use the same uv version, 0.13.13, when reproducing the resolver check. Keep existing locks for exact versions.

Setup and fetch need network access. Fetch rebuilds the [text corpus](../../research/corpus-card.md) from public pinned files and retrieves the five allowlisted [mmBERT files](../../v2edit/base.py) without a Hugging Face account. The remaining stages set the Hub and Transformers offline flags. Preflight verifies the frozen corpus manifest, all four training and development JSONL files and every base asset. The training program records its selected weights, data and source hashes, base revision, seed, thresholds and timings under `.local/v2/edit/trial214`. Capture the doctor output separately for the hardware record.

`start` requires a new run name. The default configuration matches seed 214 and the original fitting candidates. Use `--fit-veto` only when reproducing the guarded fitting variant. The trainer computes the strict and expanded arms and their supervised and reward continuations. The [registry](../../research/experiment-registry.md) gives the selection rule. The smoke check reloads both heads and repeats six development predictions across three language buckets. It never scores the independent test set.

## Recover an interrupted run

If a complete epoch exists on the original machine, run the same command with `resume`. Keep the device, source revision, data, seed and optional fitting flag identical.

```sh
lab/linux/kit.sh "$device" resume trial214 --seed 214
lab/linux/kit.sh "$device" check trial214
```

The trainer restores the head, AdamW state, CPU random state and completed epoch. It rebuilds embeddings and deterministic epoch order. A partial epoch runs again. Before the first completed epoch, start with a fresh name. Keep a single writer per run. A change in device, seed, code, fitting rules or corpus invalidates checkpoint identity. For example, restore a CUDA run on another compatible CUDA machine for continued training. CPU inference can still load the exported heads. Do not assume bit-for-bit training across different GPUs or software versions.

Create bundles with the trainer idle. The source host prints each archive's SHA-256. Keep these digests separately. The command refuses to overwrite an existing file.

```sh
lab/linux/kit.sh "$device" snapshot trial214 .local/v2/linux/epochs.tar.gz
lab/linux/kit.sh "$device" export trial214 .local/v2/linux/heads.tar.gz
```

* A snapshot contains only completed branch checkpoints and their matching loss curves. It excludes the pilot's temporary state. Keep this recovery archive private.
* An inference export contains exactly five files. They are `report.json`, plus `config.json` and `model.safetensors` for each of `selected` and `contextual`. The encoder, example predictions, source data, optimizer states and logs stay out. The contextual head still needs its pinned base.

From the Mac, set `EDIT_PYTHON` to the existing Python executable and use a configured SSH host alias with a previously verified host key. Supply the absolute remote archive path and its trusted SHA-256. The following commands use shell variables for those values. The transfer helper copies one named file into a temporary path and verifies it before retaining it.

```sh
export EDIT_PYTHON="$PWD/.local/v2/edit/env/bin/python"
lab/linux/pull.sh "$SSH_ALIAS" "$REMOTE_EPOCHS" "$EPOCH_SHA256" trial214-epochs
lab/linux/pull.sh "$SSH_ALIAS" "$REMOTE_HEADS" "$HEAD_SHA256" trial214-heads
lab/linux/kit.sh cpu verify .local/v2/linux/received/trial214-heads.tar.gz "$HEAD_SHA256"
```

To recover on another machine with matching setup, put the verified checkpoint bundle there. Restore into a new run and then resume. This example assumes `EPOCH_ARCHIVE` names the local bundle on that machine.

```sh
lab/linux/kit.sh "$device" restore recovered214 "$EPOCH_ARCHIVE" "$EPOCH_SHA256"
lab/linux/kit.sh "$device" resume recovered214 --seed 214
lab/linux/kit.sh "$device" check recovered214
```

## Optional Vast instance cleanup from the Mac

Preview one action with the exact instance ID from the provider console. These invocations only print a command.

```sh
lab/linux/vast.sh stop "$INSTANCE_ID"
lab/linux/vast.sh destroy "$INSTANCE_ID"
```

[Stopping](https://docs.vast.ai/cli/reference/stop-instance) retains data and [storage charges continue](https://docs.vast.ai/guides/instances/manage-instances). [Destroying](https://docs.vast.ai/cli/reference/destroy-instance) permanently deletes the instance and its local data. Verify the transferred files first. Only for a separately authorized action, add `--execute` to the one chosen command on the controlling Mac. It uses the local Vast CLI configuration and preserves the provider's interactive destroy confirmation. The wrapper accepts one positive numeric ID. It never searches for or creates instances.

## Tests and limits

On the Mac, use the existing editor environment. On Linux use the Python executable produced by setup. The integration test writes an isolated run under `lab/linux/.local`, reuses the read-only corpus and base, and tests recovery with one training branch omitted from the transferred checkpoint set. It compares both reloaded weight files and the reconstructed loss curve against the uninterrupted run. The file transfer test uses a local stand-in for scp. The provider tests exercise dry runs and rejected arguments.

```sh
EDIT_INTEGRATION=1 .local/v2/edit/env/bin/python -B lab/linux/test_kit.py
```

All six tests passed on Apple Silicon using the existing CPU environment. After transferring 11 of 12 checkpoint pairs, the resumed run reproduced both weight files and the missing branch's loss curve byte for byte.

The Linux dependency plans were resolved and dry-run checked for CPython 3.12 x86-64 manylinux 2.28. The CPU plan has 26 distributions and CUDA has 45. The CLI help for Vast 1.14.0 was inspected with an isolated home and no credentials. Linux installation, physical NVIDIA hardware, a live SSH transfer and provider actions remain untested. No instance was created, stopped or destroyed.
