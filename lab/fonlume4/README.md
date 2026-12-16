# FonLume 4 laboratory

[Paper](../../research/fonlume4/paper.md) · [PDF](../../research/fonlume4/paper.pdf) · [Result files](../../research/fonlume4/results) · [Hugging Face](https://huggingface.co/collections/davia1337/fonlume-4-6b2096cc96a09ce3b5ced3a5) · [Mac demo](https://github.com/davi-1337/fonlume-3-demo)

The lab separates speech recognition from editing. One can change a date before the other ever sees it. We measure both independently. All examples in the public text extensions are fictional or synthetic. Keep recordings, upstream references, individual predictions and host-specific data in private working directories.

## What to read first

| Question | Design | Outcome |
|---|---|---|
| When should we change a transcript? | [Original protocol](protocol.md) and [editing literature](reading/editing.md) | More correct edits and clean copies than C4, two warnings over the limit |
| Do recurrent updates help? | [Two-pass study](loop-study.md) | Lower development loss with full gradients and pass dropout. Only one seed |
| Can training data resolve formatting mistakes? | [Cadence plan](extension-study.md) and [data](extension) | Fixed a development example, fewer exact edits than the original dropout fit on the short transfer test |
| Why did the original count hide missing text? | [Error analysis](diagnostics) and [exploratory verifier](preservation) | Eleven interventions, two fewer exact edits and 1,939 fewer missing occurrences |
| Does acoustic adaptation travel across datasets? | [Speech literature](reading/speech.md), [paired comparisons](VOICE-METRICS.md) and [sensitivity tests](speech_analysis) | No consistent gain. The clean-only control beat noise training on development |

The [temporal residual](acoustic-study.md) was interrupted. We do not compare or release incomplete weights. The separate-pass run and the first expanded run retained training reports but failed to transfer complete selected checkpoints. The expanded training was repeated from the base. The repeated checkpoint is the one released. The fitted omission check was added after observing omissions on the original tests.

## Verify published measurements without a GPU

From the repository root, use Python 3.11 or newer.

```sh
python3 research/fonlume4/verify.py
uv run research/fonlume4/render.py
```

The first command checks the six paper tables against machine-readable results. The second rebuilds the PDF and both charts. For inference, use the demo. The rest of this guide reproduces the research runs, which require separate dependencies and substantial compute.

## 1. Prepare private inputs

Use the repository root as the working directory. The [text recipe](text_data) freezes sources, group splits and deduplication. The [extension](extension) adds 2,414 training examples without changing the 464 development cases. The [evaluation guide](evaluation) links each scorer, license and split. Review those terms before fetching. The preparation script writes input-only requests separately from evaluation references.

```sh
umask 077
lab=lab/fonlume4
work=.local/v4
uv run --no-project --python 3.12 --with tokenizers==0.23.3 --with rapidfuzz==3.14.7 \
  python "$lab/text_data/build.py" --fetch
python3 "$lab/extension/build.py"
cmp "$lab/text_data/manifest.json" "$work/text_data/manifest.json"
cmp "$lab/extension/manifest.json" "$work/extension/manifest.json"
python3 "$lab/evaluation/prepare.py" --fetch --suites dc transfer
```

The audio ledger points to 4,096 training and 128 development recordings. Read the [voice recipe](voice_data) for licenses, source revisions, storage and exclusion checks. Rebuild from upstream training splits on your own machine. No recording ships with this project.

```sh
uv venv --python 3.12 "$work/voice-env"
py="$work/voice-env/bin/python"
uv pip install --python "$py" -r "$lab/voice_data/requirements.txt"
"$py" "$lab/voice_data/pack.py" build --fetch --raw "$work/raw" --out "$work/pack"
"$py" "$lab/voice_data/pack.py" verify --out "$work/pack"
"$py" "$lab/voice_data/pack.py" compress --out "$work/pack"
```

## 2. Train on one eight-GPU host

The reference host had eight NVIDIA A100 SXM4 40 GB devices and PyTorch 2.8.0 with CUDA 12.8. Start with the `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime` image, curl, Python with venv support and the repository at `/workspace`. The scripts do not rent a host or manage billing. Stop and release any host you provision. Finish data preparation before reserving compute where possible.

Stage the following private files under `/workspace`. Only stage data you are entitled to process on the target machine. Keep the AASR, NURC-SP and EdAcc data on the local evaluation machine.

| Prepared files | Destination |
|---|---|
| `.local/v4/text_data/{train,dev}.jsonl` | `.local/v4/text_data/` |
| `.local/v4/extension/{train,dev}.jsonl` | `.local/v4/extension/` |
| `.local/v4/pack/audio.flac` and the two corresponding JSONL files | `audio/` |
| `.local/v4/evaluation/dc-inputs.jsonl` | `evaluation/` |

The bootstrap script downloads the pinned bases and FLEURS test audio and creates separate environments for the backbones. The text environment uses Transformers 4.57.6, while speech uses 5.27.1. The original training modules and run identifiers remain unchanged. The staging helper verifies the two tokenized mixtures, voice manifests and speech base against the published logs.

```sh
cd /workspace
lab=lab/fonlume4
bash "$lab/bootstrap.sh"
bash "$lab/run.sh" prepare
bash "$lab/run.sh" unpack
bash "$lab/run.sh" extended
bash "$lab/run.sh" clean
```

This recipe reproduces the published training configurations. To run all controls, use a new output directory for every fit and use the full development comparison. These commands assume the expanded and clean fits above are complete. The baseline uses rank eight. The other editor arms learn dense matrix offsets over a frozen backbone.

```sh
for arm in lora dense late tied split drop voice; do
  bash "$lab/run.sh" "$arm" || exit 1
done
python "$lab/choose.py" editor lora dense late tied split drop extended --out editor-choice.json
python "$lab/choose.py" speech voice clean --out voice-choice.json
```

The trainer saves development histories and numbered checkpoints. Selection rechecks the minimum, tie handling, development split, base identity, completion and hashes of the winning tensors. Results can differ across repeated runs. The [published selection](../../research/fonlume4/results/edit-selection.json) compares only checkpoints whose transfers could be verified. The experimental BF16 file format stores independent full offsets. A generic LoRA loader cannot apply it.

## 3. Evaluate before packaging

The original editor comparison uses the public Dictation Cleanup scorer on the English held-out set. The published C4 baseline comes from an earlier release. Predictions are private. You can reproduce the new editor in isolation. Run on the selected host with the paths from step 2.

```sh
bash "$lab/run.sh" test-editor extended --tasks dc
bash "$lab/run.sh" test-voice voice clean
speech_env/bin/python "$lab/voice_metrics.py" fleurs \
  --model clean=results/clean --model voice=results/voice --out fleurs-summary.json
```

Use the [evaluation commands](evaluation) for matched runs, paired scoring and the external references. Fit and replay the [omission check](preservation) on a separate file. Report both direct and routed scores. The default demo applies the check to nonempty generated edits. For the full [audiobook test](READINGS4.md), substitute `--weights /workspace/clean` to match the selected run. See [conversation analysis](speech_analysis) for the local MLX test and [AASR](aasr) for the distinction between descriptive local measurements and the rubric benchmark.

The [local decoder](evaluation/mac.py) supports speed tests on the 144 synthetic requests. The [batch evaluator](evaluation/batched.py) can replay raw C4 and FonLume 4 without the final omission check when the training run folders are available. Precision, padding and different instructions can change scores. Do not merge measurements from different protocols.

## 4. Export just the updates

Run on the host with the verified run directories. The final checker requires NumPy and the original, unencoded extension records. The packager checks verifier training and development hashes, coefficients and cutoff and requires an empty destination.

```sh
speech_env/bin/python "$lab/preservation/fit.py" --records .local/v4/extension --out guard
python "$lab/package.py" editor extended export/edit --verifier guard
python "$lab/package.py" speech clean export/voice
```

The exports contain offsets, manifests and training summaries. Include the appropriate license, credits and model card when distributing. The public [Edit](https://huggingface.co/davia1337/FonLume-4-Edit-3B) and [ASR](https://huggingface.co/davia1337/FonLume-4-ASR-2B) releases include paired aggregates and notices alongside these files. The [pinned demo files](https://github.com/davi-1337/fonlume-3-demo/blob/main/weights.json) identify exact runtime artifacts separately from later documentation revisions.

## 5. Limitations of a rerun

The paper distinguishes confirmatory targets from exploratory interventions. Both original targets were missed. Public examples can have appeared during pretraining. Prior releases used several of the same evaluation sets. The development data influenced multiple choices. The bilingual diagnostic uses short synthetic examples, and the speech training set represents few speakers and domains. Exact-string tests miss some good paraphrases. Missing-word counts can also penalize harmless rewrites. The experiments do not support a global performance ranking.
