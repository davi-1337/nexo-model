# Fonlume 2 ASR-450M

S2 adapted [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) on the Mac. The [fixed protocol](../../research/nano-protocol.md) selected step 128. Its adapter increased errors in both languages on held-out readings. Keep the original recognizer for comparisons. The [larger model](../large/README.md) has its own weights, commands and results.

## Listen to one example

Start in `nexo-model` with the prepared local assets. This command prints the selected adapter's transcription.

```sh
P=.local/v2/nano/env/bin/python
export HF_HUB_OFFLINE=1
AUDIO=.local/v2/speech/wav/5417_3702_000042.wav
afplay "$AUDIO"
"$P" lab/nano/study.py transcribe --language pt --audio "$AUDIO"
```

To compare the original and selected adapter on the same PCM, run the following from the same directory. The sample is a public LibriVox reading via [MLS](https://openslr.org/94/), decoded to mono 16 kHz WAV under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The recorded base output begins “O Ateneu de Raul Pompeia, capítulo IX.” The update changes the given name to “rao”. Compare the saved reference with both outputs in `.local/v2/nano/holdout.jsonl`.

```sh
"$P" - "$AUDIO" pt <<'PY'
import sys
import soundfile as sf

sys.path.insert(0, "lab/nano")
from study import check, chosen, network, predict

check()
wave, rate = sf.read(sys.argv[1], dtype="float32")
if wave.ndim != 1 or rate != 16000:
    raise ValueError("Use mono 16 kHz audio")
for label, model in [("base", network(False)), ("adapted", network(checkpoint=chosen()))]:
    print(label, predict(model, wave, sys.argv[2]))
PY
```

For English, set `AUDIO=.local/v2/speech/wav/174-50561-0008.wav` and use `en`. The default CLI language is `auto`. Use short recordings with speech. The direct Nano CLI has a limit of 112 generated tokens and omits the silence filter. The base once produced “I'm not sure.” on one second of zeros. A separate filter in the transfer test rejects digital silence.

## Rebuild in a fresh checkout

Use Apple Silicon and Python 3.12. Build the [public speech corpus](../speech/README.md) through `corpus.py` first. The following commands assume an empty Nano directory. Skip environment creation if the environment already exists. The pinned [BF16 weights](https://huggingface.co/mlx-community/cohere-transcribe-2.0-nano-bf16/tree/c1deba980735741aa1bbfc82dd915a97aeb04154) are downloaded anonymously. The script checks the model SHA-256 against `bc24faf2d56b6b2f0c2d566d1380905b2974d52a7e0d48f9955bc3fa44af5aaa`.

```sh
uv venv --python 3.12 .local/v2/nano/env
P=.local/v2/nano/env/bin/python
uv pip install --python "$P" -r lab/nano/requirements.txt
"$P" lab/nano/study.py fetch
export HF_HUB_OFFLINE=1
"$P" lab/nano/study.py pilot
"$P" lab/nano/study.py train
"$P" lab/nano/study.py dev
"$P" lab/nano/study.py holdout
```

The [pilot](results/pilot.json) verified an identical next step after restoring optimizer and adapter state. [Training](results/latest.json) updated 131,072 parameters on 1,024 clips, about 3.99 hours of public readings. The 256 updates took 74.11 seconds in total. Each checkpoint stores the optimizer and adapter, with 32 steps between saves. After an interruption with a saved checkpoint, use `"$P" lab/nano/study.py resume`. The normal training command refuses to overwrite an existing log. Evaluations replace timing and prediction traces in `.local/v2/nano`.

The [development run](results/dev.json) compared steps 128 and 256 on 24 recordings per language. The [decision](results/choice.json) identifies the selected adapter at `.local/v2/nano/128/adapter.safetensors`. A fresh process compared the base and selected weights on the same 200 [held-out clips](results/holdout.json).

| Speech | Reference words | Base errors | Adapter errors |
|---|---:|---:|---:|
| Portuguese readings | 3,095 | 148 | 172 |
| English readings | 2,162 | 42 | 46 |
| NURC-SP conversations | 1,915 | 135 | 128 |

## Optional transfer checks

Use the original [Tarsila-ASR shard zero](https://huggingface.co/datasets/nilc-nlp/TARSILA-ASR/blob/2785788cf674adc35caf83c297942dab3592a1b8/data/test-00000-of-00017.parquet) at `.local/external/test-00000-of-00017.parquet` and install FFmpeg. Prepare the separate [EdAcc sample](../../research/speech-transfer.md) before running the second command. Both collections stay outside training. The NURC-SP source has noncommercial and no-derivatives conditions. Keep conversations and references local.

```sh
"$P" lab/nano/transfer.py
"$P" lab/nano/accent.py
```

The [NURC-SP report](results/transfer.json) covers 100 clips. Supplying Portuguese to the base reduced its count from 136 to 135. The EdAcc command writes `.local/v2/nano/accent.json` with counts for two speakers in one conversation. No Nano result for that conversation is claimed here.
