# Fonlume 2 ASR-2.15B

S3 evaluates Cohere Transcribe 2 and two small updates for English and Brazilian Portuguese. **Use the original 6-bit model with the digital silence check for local experiments.** Both updates miss the [decision rule](../../research/large-protocol.md). See the [model card and measurements](../../research/large-results.md) and [machine-readable results](results/). The app is unchanged.

## Listen on the prepared Mac

Start in the `nexo-model` directory. These commands use the same waveform, verbatim mode and language. They print the transcription without writing a history.

```sh
P=.local/v2/nano/env/bin/python
export HF_HUB_OFFLINE=1
AUDIO=.local/v2/speech/wav/5417_3702_000042.wav
afplay "$AUDIO"
"$P" lab/large/large.py transcribe --base --language pt --audio "$AUDIO"
"$P" lab/large/large.py transcribe --language pt --audio "$AUDIO"
"$P" lab/large/cuda_transcribe.py --language pt --audio "$AUDIO"
```

Listen for “capítulo nove”. The original model writes “capítulo IX”. The Mac update also loses the last letter of “Raul”. The A100 update writes “capítulo nove”, matching the written reference. All three recognize the same chapter. Only the final command uses the adapter trained on CUDA. All three run locally on Apple Silicon.

Try two more Portuguese clips and an English reading. Set `--language en` for English. The default `auto` allows an unknown language. Use a mono 16 kHz WAV between one sample and 35 seconds long. The model can stop at 112 generated tokens, so keep inputs short.

```sh
afplay .local/v2/speech/wav/5417_3702_000005.wav
afplay .local/v2/speech/wav/5417_3702_000088.wav
AUDIO=.local/v2/speech/wav/174-50561-0008.wav
afplay "$AUDIO"
"$P" lab/large/large.py transcribe --base --language en --audio "$AUDIO"
"$P" lab/large/large.py transcribe --language en --audio "$AUDIO"
```

The Portuguese clips show both directions of the Mac update. It recovers “estátua de deusa” and drops the pronoun in “não o conhecia”. In the English example “a roundel, lady” changes to “around, old lady”. These readings come from LibriVox via [MLS](https://openslr.org/94/) and [LibriSpeech](https://openslr.org/12/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The local corpus decodes FLAC to PCM. The [data card](../speech/DATA.md) gives attribution and split details.

## Prepare a fresh checkout

Use Python 3.12 with uv. Skip environment creation when the Nano environment already exists. For the readings, run the [speech preparation steps](../speech/README.md) through `corpus.py`. S3 needs the resulting manifest and WAV files. The base transcription command works with just the environment and model files.

```sh
uv venv --python 3.12 .local/v2/nano/env
P=.local/v2/nano/env/bin/python
uv pip install --python "$P" -r lab/nano/requirements.txt
"$P" lab/large/download.py --fetch
export HF_HUB_OFFLINE=1
"$P" lab/large/download.py
"$P" lab/large/test_large.py -v
```

The download uses public, revision-pinned HTTPS links and checks [SHA-256 digests](assets.json) before accepting a file. The study uses MLX 0.32.5 and mlx-audio 0.6.10. The Python scripts load a local directory and disable implicit Hub login. The model file alone takes 2.10 GB.

## Train and evaluate on Apple Silicon

Use fresh local storage for independent runs. A training command refuses to overwrite `.local/v2/large/latest.json`. The following commands save step 32, restart the process and continue through step 64. On interruption use `resume` after any complete checkpoint. The pilot runs separately. Dev chooses one strength, then a new process checks the saved selection before scoring. Rerunning evaluation replaces local traces and timing files, so keep the original folder for comparison.

```sh
"$P" lab/large/large.py pilot
"$P" lab/large/large.py train --half
"$P" lab/large/large.py resume
"$P" lab/large/large.py dev
"$P" lab/large/large.py holdout
"$P" lab/large/replay.py
"$P" lab/large/language.py
```

The trained adapter is `.local/v2/large/64/adapter.safetensors`. Use it together with the matching base, source files, speech manifest, `dev.json` and `choice.json`. Independent copies of the decision and original timing data are in [results](results/). The [language comparison](../../research/large-language.md) uses development data only.

## Additional checks

Install FFmpeg for NURC-SP. Prepare the [EdAcc development sample](../../research/speech-transfer.md) and keep [Tarsila shard zero](https://huggingface.co/datasets/nilc-nlp/TARSILA-ASR/blob/2785788cf674adc35caf83c297942dab3592a1b8/data/test-00000-of-00017.parquet) under `.local/external/test-00000-of-00017.parquet`. Check the source terms before downloading. Use these external inputs only for local evaluation. The scripts verify their hashes, process clips in memory and save counts without conversation text.

```sh
"$P" lab/large/external.py
"$P" lab/large/check.py
"$P" lab/large/audit.py
```

For the separate [CUDA training run](../linux/cohere/README.md) use its original `adapter.safetensors` and `report.json` in `.local/v2/cloud/cohere`, and the matching training manifest in `.local/v2/cloud/train.jsonl`. The replay checks the exact adapter digest and fixed scale. It writes to `.local/v2/large/cuda`. The audit checks these additional results when present.

```sh
"$P" lab/large/cuda_eval.py
"$P" lab/large/audit.py
```

The local raw traces under `.local/v2/large` retain public reading IDs, hypotheses, references, measured timings and hashes. The repository contains only small reports. The independent audit recomputes reading edit distances, inspects all checkpoints, confirms matching controls and checks external totals. A fresh external inference run is required to recheck how conversation text became those totals.
