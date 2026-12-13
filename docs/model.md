---
license: apache-2.0
library_name: mlx
base_model: mlx-community/Qwen2.5-1.5B-Instruct-4bit
base_model_relation: adapter
datasets:
- davia1337/NexoCorpus
- davia1337/NexoBench
language: [pt, en]
tags: [mlx, lora, text-generation]
---
# Nexo-1-1.5B · research checkpoint

An experimental LoRA for editing short synthetic dictated quantities in PT-BR, English and mixed text. It can omit conditions, reverse polarity and translate. No automatic insertion, high-stakes use or clinical use. This release is **incompatible with the native Nexo app**. It requires local MLX-LM for research. See the [report](https://github.com/davi-1337/nexo-model/blob/main/docs/report.md) for evaluation.

Mean normalized character edit distance on 30 PT-BR, 30 English and 20 mixed synthetic development texts fell from .6910, .2608 and .6450 with the base to .0344, .0454 and .0637 with the adapter. Template-specific rules scored zero. The adapter changed “Até agora li 30 capítulos.” into “Ainda não li 30 capítulos.” It also removed “if possible” from a request. On the public 54-row benchmark it dropped two hedges and changed four questions into statements. Zero human ratings or acceptance-time studies. These results say nothing about speech recognition performance.

Reproduce with [source e07d238](https://github.com/davi-1337/nexo-model/tree/e07d238264543179ea91d67edd7929a52ae1bc7e). Run `make setup fixtures` after cloning. For this Hub revision, use the immutable commit from Files and versions in the following command. Use a clean checkout to avoid mixing exports.

```sh
uv run hf download davia1337/Nexo-1 --revision <commit> --local-dir .local/export
(cd .local/export && shasum -a 256 -c SHA256SUMS)
make verify-release
```

The adapter SHA-256 is c9fe0e1ea614da475e770b8edc32a2ea442534d385ab7d5bbb7403e671f230b6. Remove .local/export to uninstall. No app settings are changed.

Base: [mlx-community/Qwen2.5-1.5B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit/tree/8b403126fc14f14cfc99bb4cfa72ecbc129ea677), 1,543,714,304 parameters, Apache-2.0. Use its tokenizer, ChatML template and im_end stop token via the pinned mlx-lm 0.32.2 environment. No thinking mode. The experimental adapter has 311,296 parameters. Only q_proj and v_proj of the last eight attention blocks are adapted, rank 8, scale 10. MLX affine 4-bit groups of 64 stay frozen. No fusion or re-quantization was performed.

After verification, try this from the source root:

```sh
HF_HUB_OFFLINE=1 uv run --offline python - <<'PY'
from lab import BASE, load, predict
model, tokenizer = load(str(BASE), adapter_path=".local/export")
print(predict(model, tokenizer, "Se der, imprime 61, quer dizer, 10 etiquetas"))
PY
```

Local training uses synthetic CC0 rows only. The Apache-2.0 research delta is excluded from Git. There is no verified app-compatible release.
