# Fonlume 2 ASR-39M

This local research model transcribes short Brazilian Portuguese and English recordings. Adapting Whisper Tiny on 1,024 readings **raised** the word error rate in both languages. Keep the app's existing recognizer. See the [model card](MODEL.md), [data card](DATA.md) and [decision rule](../../research/speech-protocol.md).

## Listen and transcribe

Run these commands in `nexo-model/lab/speech` on Apple Silicon after setup. The example uses a 10.31-second reading. Keep the original WAV for both runs.

```sh
AUDIO=../../.local/v2/speech/wav
afplay "$AUDIO/4067_3313_000054.wav"
uv run --locked --offline python model.py pt "$AUDIO/4067_3313_000054.wav" --untuned
uv run --locked --offline python model.py pt "$AUDIO/4067_3313_000054.wav"
uv run --locked --offline python model.py en "$AUDIO/6313-76958-0011.wav"
uv run --locked --offline python model.py en "$AUDIO/5694-64029-0019.wav"
```

The adapter restores “cuida bem na” in the first clip, then changes “fácil” to “faço”. The second recording starts with “These they spread out”. The third exposes a name error. Compare all three against the references in the [model card](MODEL.md). These are readings by LibriVox volunteers, released via [MLS](https://openslr.org/94/) and [LibriSpeech](https://openslr.org/12/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The local copies decode source FLAC to PCM WAV.

For another recording pass `pt` or `en` and a mono 16 kHz WAV up to 30 seconds. The CLI prints the transcription. It does not keep a history or apply the app's silence policy. Use it on speech only. No microphone, app installation or login is needed.

## Build from public inputs

Tested with an M4 Pro, 24 GiB, macOS 26.7 and Python 3.12 via uv. The nested project has its own lockfile. Downloads plus prepared speech occupy about 3.6 GiB, plus the Python environment. The first two commands require network access. The remaining speech commands use local assets and cached packages.

```sh
uv sync --locked
uv run --locked python fetch.py
export HF_HUB_OFFLINE=1
uv run --locked --offline python -m unittest -v
uv run --locked --offline python corpus.py
uv run --locked --offline python train.py --stop-halfway
uv run --locked --offline python train.py --resume
uv run --locked --offline python evaluate.py dev
uv run --locked --offline python evaluate.py holdout
uv run --locked --offline python verify.py
```

File hashes, paths and exact revisions are in [assets.json](assets.json). The downloader verifies existing files. For a clean second run, set `SPEECH_DATA` to another absolute directory inside ignored local storage before starting. For example, from this directory run `export SPEECH_DATA="$PWD/../../.local/v2/speech-replica"`. Use the same value in each command. Never point multiple active runs at the same directory.

Training saves adapter and optimizer states every 32 updates. The two commands above force a process restart at step 128. Use `train.py --resume` after an interruption with a complete checkpoint. Running `train.py` once on a fresh directory trains all 256 steps. The training loop refuses to overwrite its log. Selection compares only trained checkpoints on the tuning slice and records the result in `chosen.json`. The separate holdout process checks the adapter digest, evaluator and corpus before decoding. Re-running evaluation replaces its timing traces. Keep an independent directory for another study.

The optional app comparison uses the already installed speech assets, a built `batch` CLI and a Brazilian Portuguese OS language pack. Adjust the path if the checkouts are elsewhere. Only this comparison needs the app.

```sh
uv run --locked --offline python evaluate.py app --batch ../../../nexo/.build/batch
uv run --locked --offline python verify.py
uv run --locked --offline python ablation.py
```

The [follow-up](../../research/speech-ablation.md) stays on development material. Results are stored under `s1b/`. The main `s1/` directory contains setup metadata, selected IDs, step logs, saved states, raw paired predictions, aggregate metrics and the independent audit. The verification command recomputes all PCM digests and repeats edit counts using a separate implementation. Raw public speech traces stay in local storage. The repository carries the recipe and small aggregate reports.

## Reuse the corpus

Only `fetch.py` and `corpus.py` are required to prepare the data. The training and evaluation APIs below read the same frozen manifest. Run after the build.

```sh
uv run --locked --offline python - <<'PY'
from corpus import load_rows, sample, sound

rows = load_rows()
for lang in ("pt", "en"):
    training = sample(rows, "train", lang, 512)
    first = training[0]
    audio = sound(first)
    print(lang, len(training), first["id"], len(audio) / 16000, first["text"])
PY
```

To use the full training pool, filter rows where `row["split"] == "train"`. Keep `dev` for model selection. Use the held-out readers only for an already fixed design. See [DATA.md](DATA.md) for limitations and provenance.
