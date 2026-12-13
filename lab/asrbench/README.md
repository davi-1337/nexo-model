# Benchmark the released Fonlume 2 ASR-2B

This benchmark compares the public LoRA at 25% strength with its exact 6-bit Cohere Transcribe 2 base on Apple Silicon. It uses the shipped loader and decoding settings. The [protocol](protocol.md) fixes the clips, transformations and decision rule. The [report](../../research/asrbench.md) describes what changed and what still fails. [Aggregate data](results/s4.json) contain no recordings, conversation transcripts or user inputs.

## Run on a prepared machine

Start in the model repository root, with the S3 readings, transfer inputs and release snapshot in the paths below. The benchmark uses one Metal process and the scorer reads its output on CPU. No login, network, editor, app installation or microphone access is needed after setup.

```sh
export HF_HUB_OFFLINE=1
P=.local/v2/nano/env/bin/python
"$P" -B lab/asrbench/test_bench.py
"$P" -B lab/asrbench/bench.py --run s4
"$P" -B lab/asrbench/score.py --run s4
```

Use a new alphanumeric name such as `s4b` throughout to repeat a run. Inference refuses to overwrite an existing directory. It keeps an unfinished run separate if interrupted. The scorer checks source, release, waveform and trace hashes. It recomputes word and character distances on all readings using an independent implementation. External checks store only counts and durations. To recheck the conversion from conversation text to counts, rerun inference on those inputs.

Output under `.local/v2/asrbench/s4/` includes `run.json`, `report.json`, and private working copies of the three traces. `readings.jsonl` holds two public-corpus predictions per clip. `external.jsonl` has no conversation text. `controls.jsonl` records model responses to generated signals. Only aggregate results belong in the source repository.

## Recreate the environment

Use the [Nano setup](../nano/README.md) through dependency installation. There is no need to fetch Nano weights. Prepare the [speech corpus](../speech/README.md) through `corpus.py` and the [EdAcc transfer slice](../../research/speech-transfer.md) through `transfer.py`. The script verifies the exact versions of the speech manifest and EdAcc selection. Use FFmpeg and the original [Tarsila-ASR shard](https://huggingface.co/datasets/nilc-nlp/TARSILA-ASR/blob/2785788cf674adc35caf83c297942dab3592a1b8/data/test-00000-of-00017.parquet) at `.local/external/test-00000-of-00017.parquet`. The external reader checks its SHA-256. Review the [source terms](../../research/speech-transfer.md) before downloading restricted evaluation material. Keep the two conversations out of training and redistribution.

For an empty release folder, the following commands download the pinned public model files. The study verifies all files in the original snapshot, including its metadata, even if a later model card cites this report.

```sh
P=.local/v2/nano/env/bin/python
"$P" -B lab/large/download.py --fetch
"$P" -B fonlume.py fetch asr --revision 6f8d0f166df6b1e8e1fbd915e3629a69b92cfae9
```

The expected model directories are `.local/v2/large/base` and `.local/v2/released/asr`. The adapter SHA-256 is `9db26e51b43f1a5fc5c36872f64401baa1b14b688b9d69bae718220efba99276`. No training outputs are required.

## Hear what the scores miss

For a public Portuguese reading where both models made eight word edits, listen for the year following the month. The next commands replay the same speech through the release CLI. Use a normal listening level. The original recording is a [Multilingual LibriSpeech](https://openslr.org/94/) reading via LibriVox under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It was decoded from FLAC to 16 kHz PCM.

```sh
AUDIO=.local/v2/speech/wav/8655_6390_000017.wav
afplay "$AUDIO"
"$P" -B fonlume.py asr --base --language pt "$AUDIO"
"$P" -B fonlume.py asr --language pt "$AUDIO"
```

To inspect results without rerunning the model, use [listen.py](listen.py). This verifies the source hashes, reconstructs only the requested public reading or generated control, then displays the saved transcripts. It writes 32-bit float WAVs so the test samples survive the round trip. Index 50 below is the same Portuguese clip under three conditions. The English sample at index 51 is from [LibriSpeech](https://openslr.org/12/) under CC BY 4.0. Conversation audio and text are excluded from this command.

```sh
"$P" -B lab/asrbench/listen.py additional 54
"$P" -B lab/asrbench/listen.py additional 50
"$P" -B lab/asrbench/listen.py noise 50
"$P" -B lab/asrbench/listen.py pause 50
"$P" -B lab/asrbench/listen.py noise 51
"$P" -B lab/asrbench/listen.py controls 2 --language pt
afplay .local/v2/asrbench/s4/additional-50.wav
afplay .local/v2/asrbench/s4/noise-50.wav
afplay .local/v2/asrbench/s4/pause-50.wav
```

Indices are zero-based within each suite. The 12 non-speech controls are grouped by duration (0.1, 1, 5 seconds) and then by zeros, noise, sine and pulse. The language setting on this command applies only to those controls. Never use these synthetic cases to estimate how often real microphones trigger false transcriptions.
