# Run Fonlume 2 on Apple Silicon

These commands run two local research previews. They require no microphone, input monitoring or Accessibility grant. Nothing is installed in Applications. Keep the original text available for review. This release has no background service.

The tested machine was an Apple M4 Pro with 24 GiB of unified memory, macOS 26.7, Python 3.12 and uv. A cold process pays for checksums and model loading. The research timings measure a ready model. Base weights alone take roughly 4.6 GB on disk for both components. The two adapters add about 2.23 MB combined.

## Edit text

From a fresh checkout, run the following. Only setup and explicit model fetches need a network connection.

```sh
git clone https://github.com/davi-1337/nexo-model
cd nexo-model
uv sync --locked
.venv/bin/python -m v2edit.nanbeige_base
.venv/bin/python fonlume.py fetch edit
export HF_HUB_OFFLINE=1
printf '%s\n' 'A chamada começa às 14h15, quer dizer, 15h15 se o sinal voltar.' 'Play it, um, once more.' | .venv/bin/python fonlume.py edit
```

The suggested Portuguese sentence is “A chamada começa às 15h15 se o sinal voltar.” The English suggestion is “Play it once more.” A message stays on one JSON line even if the candidate has line breaks. Keep the process alive and feed it one request per line to avoid reloading the model. No history is saved by this program. Commands entered directly at a shell may remain in shell history.

The default rejects some risky changes. If the candidate changes “dezoito por cento” to “10%”, the reason is `unsupported_number` and the suggestion preserves the input. Inspect a candidate with `--raw`. Use `--serial` for the reference decoder and `--base` for a rollback to the underlying model. All paths require review. Empty responses, ambiguous control tokens, a prompt over 416 tokens including the system template or hitting the 96-token cap fall back to the input. The model was trained for short messages. It can still hallucinate, omit words or invent a decision.

## Transcribe speech

Use the same checkout. The audio packages have a separate environment. For your own test, point `AUDIO` at a 16 kHz mono WAV with up to 35 seconds of actual speech. For the public example below, run the [speech data preparation](../lab/speech/README.md) through `corpus.py` first. There is no audio in the model download.

```sh
unset HF_HUB_OFFLINE
uv venv --python 3.12 .local/v2/nano/env
P=.local/v2/nano/env/bin/python
uv pip install --python "$P" -r lab/nano/requirements.txt
"$P" lab/large/download.py --fetch
"$P" fonlume.py fetch asr
export HF_HUB_OFFLINE=1
AUDIO=.local/v2/speech/wav/5417_3702_000042.wav
afplay "$AUDIO"
"$P" fonlume.py asr --language pt "$AUDIO"
"$P" fonlume.py asr --base --language pt "$AUDIO"
```

Listen for “capítulo nove”. The base uses the Roman numeral IX. Use `--language en` for English or omit the flag for automatic handling. Scored readings used the known language. The silence test checks near-zero digital samples. It cannot verify that a noisy room contains speech. The decoder has a 112-token ceiling. Compare clips individually. No real-time guarantee follows from a file measurement.

## Validation and rollback

[Release revisions](release.json) select immutable Hub commits. The two manifests pin the training and inference bases. The CLI verifies the adapter tensors and configuration separately from their hosting metadata. To check package contents, run the following from the repository root.

```sh
(cd .local/v2/released/edit && shasum -a 256 -c SHA256SUMS)
(cd .local/v2/released/asr && shasum -a 256 -c SHA256SUMS)
.venv/bin/python -B -m unittest v2edit.test_review v2edit.test_lookahead
```

If hashes differ, preserve the suspect folder for inspection and fetch into a new empty directory with `--adapter PATH`. Pass the same argument to the inference command. To stop using a component, stop its CLI and retain the original transcript. The existing Nexos installation does not load these packages.

The [A100 trainer](../lab/linux/nanbeige/README.md) uses the native PyTorch architecture. The MLX implementation uses its own native model and the project constructs the non-thinking prefix explicitly. Transformers can issue a generic configuration warning about the Nanbeige model type or a deprecated RoPE field. Check the locked environment, 44 cache entries and exact token IDs before treating a new runtime as compatible.

## Recorded release check, 13 December 2026

The prepared Mac and a separate clean source export both loaded the selected packages. In the clean export we synced the locked editor environment, reused the pinned local base files and the separate speech environment, and fetched the public adapters without a Hub login. All files covered by SHA256SUMS matched. With Hub access disabled, the staged and downloaded adapters produced identical text on the same Portuguese WAV and five text probes. We also repeated the released path after updating the external score table. These checks do not cover a fresh Mac with no preinstalled tools.

| Input | Offline suggestion |
|---|---|
| A reunião ficou para quarta, quer dizer, sexta depois do almoço. | A reunião ficou para sexta depois do almoço. |
| Send the slides on Tuesday, I mean, Thursday if everyone agrees. | Send the slides on Thursday if everyone agrees. |
| O pacote maior custa 10 e o menor custa 7. Corrige pra 8. | Preserved as ambiguous. |
| A economia de água chegou a dezoito por cento. | Preserved because the model introduced an unsupported number. |

The rechecked serial preview retained all 20 clean inputs in each language group and fixed 10 of 16 in Portuguese, 10 of 16 in English and 8 of 16 in mixed input. These are the same 108 items used above. They are not new evidence of generalization.
