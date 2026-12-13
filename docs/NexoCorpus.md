---
license: cc0-1.0
language: [pt, en]
size_categories: [n<1K]
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: validation
    path: dev.jsonl
---

# NexoCorpus · synthetic text pilot v1

Ten original training families and ten separate development families exercise small edits involving quantities. Each family covers Brazilian Portuguese, English and mixed text. Local code expands 540 training rows (180 per language) and 80 development rows (30, 30, 20). None were filtered out. We reserved separate families for [NexoBench](https://huggingface.co/datasets/davia1337/NexoBench).

Each line describes one synthetic utterance. The source wording contains either an immediate numerical correction, an initial hesitation or neither. The clean alternative comes directly from the template with the intended value. The first prefix copies available evidence until the first number. Character offsets are Unicode code points with exclusive ends. Each group shares a template, including its translations. Required text is one whole reference. Forbidden is a distractor value. An empty revisions list means there was no recognizer. There are no speakers, recordings, human judgments or private dictations.

The original synthetic rows are dedicated under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/), allowing training, modification and redistribution. The generator is Apache-2.0. No third-party weights or external text are included. Narrow vocabulary and shared corruption patterns make these examples easy for rules. Do not infer real speech quality, timing or human editing cost.

Rebuild using [the generator](https://github.com/davi-1337/nexo-model/blob/e07d238264543179ea91d67edd7929a52ae1bc7e/corpus.py) with Python 3.12 and uv. Run `uv sync --locked` and `make fixtures` in that source snapshot. Compare the printed SHA-256 values against SHA256SUMS. The script checks IDs, spans, prefix causality and cross-split duplicates. Human annotation and audio coverage remain open.
