# Nexo model lab

On an M4 Pro, the adapter changed “Se der, imprime 61, quer dizer, 10 etiquetas” to “Se der, imprime 10 etiquetas.” The untuned model translated it and retained both numbers. On another input the adapter changed “Até agora li 30 capítulos.” into “Ainda não li 30 capítulos.” That reversal blocks automatic insertion.

This repository trains a research editor for dictation. The [app](https://github.com/davi-1337/nexo) runs independently. Its runtime does not load this experimental adapter.

## Five-minute local run

Use Apple Silicon with MLX Metal, Python 3.12, Make, uv and at least 3 GB free. The initial 890 MB model download depends on bandwidth. We tested macOS 26.7 on an M4 Pro with 24 GiB. No microphone or login is needed.

```sh
git clone https://github.com/davi-1337/nexo-model
cd nexo-model
make setup
make doctor fixtures test
make baseline train-smoke train evaluate export verify-release
uv run --offline python compare.py .local/q25-dev.json .local/export-dev.json
```

Only setup downloads dependencies and the pinned base. Each training target writes to its own directory beneath .local. The default evaluation uses development text. Inspect .local/export/manifest.json, freeze its adapters.safetensors hash, then explicitly run:

```sh
make bench FROZEN=$(shasum -a 256 .local/export/adapters.safetensors | cut -d ' ' -f1)
```

This public benchmark is synthetic. There is no private challenge data here. Inspect .local/export-bench.json for individual predictions. The native app does not support the MLX research adapter. To roll back, keep using the deterministic editor. Deleting this checkout removes the run artifacts. uv and Hugging Face may also keep shared download caches.

## What runs

```text
original templates → family splits → training chats → frozen int4 base + LoRA
                                      dev prompts → greedy generation
                                                      ↓
                           full references ← numeric + edit-distance scorer
                                                      ↓
                       hash-checked adapter → fresh process → public benchmark
```

- [Technical report](docs/report.md), [training and failure analysis](docs/research.md), [model card](docs/model.md)
- [NexoCorpus](docs/NexoCorpus.md) and [NexoBench](docs/NexoBench.md) describe the rights, splits and annotation policy. Original synthetic rows are CC0-1.0. Original code uses [Apache-2.0](LICENSE).
- [Exchange contract](schema/golden.json) v1 uses segment IDs and monotonic milliseconds. Run `make doctor` for positive and negative validation.

For an optional comparison download the extra candidates with `HF_HUB_DISABLE_XET=1 uv run --locked python fetch.py q3 q35 refiner`, then run `make screen`. These screens use the first eight development rows. They do not reproduce upstream speech pipelines.

If model files are missing, reconnect and repeat setup. On a digest mismatch restore the pinned files and regenerate the export from a trusted run. Do not use an unchecked checkpoint. If the Metal check fails, confirm that Python and uv are native arm64 processes. No CPU training result has been validated.

See [contributing](CONTRIBUTING.md), [security](SECURITY.md), [changes](CHANGELOG.md) and [notices](NOTICE).

## Public artifacts

- [NexoCorpus v1](https://huggingface.co/datasets/davia1337/NexoCorpus/tree/cda8f3baecebdafb372518aeade151f00a0653a1)
- [NexoBench v1](https://huggingface.co/datasets/davia1337/NexoBench/tree/5856013ac2de8d89cd20d8872170b2090d5e0c35)
- [Nexo-1](https://huggingface.co/davia1337/Nexo-1/tree/ecd11cbf746f84e8aabf2300ff4047214c803f4f) is a research adapter for MLX only. Review every output. Never route it to automatic insertion.

Browse the [collection](https://huggingface.co/collections/davia1337/nexo-6b1ec4c7d1e2f4a43caed343). To skip training and evaluate the published checkpoint in a fresh checkout after setup and fixtures:

```sh
uv run hf download davia1337/Nexo-1 --revision ecd11cbf746f84e8aabf2300ff4047214c803f4f --local-dir .local/export
(cd .local/export && shasum -a 256 -c SHA256SUMS)
make verify-release
make bench FROZEN=c9fe0e1ea614da475e770b8edc32a2ea442534d385ab7d5bbb7403e671f230b6
```
