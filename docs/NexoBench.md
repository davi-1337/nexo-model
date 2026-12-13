---
license: cc0-1.0
language: [pt, en]
size_categories: [n<1K]
configs:
- config_name: default
  data_files:
  - split: test
    path: bench.jsonl
---

# NexoBench · synthetic text pilot v1

Public, unsealed text evaluation with 54 original synthetic cases across six scenario families, 18 each in Brazilian Portuguese, English and mixed text. None were excluded. This set shares the corruption mechanics of [NexoCorpus](https://huggingface.co/datasets/davia1337/NexoCorpus). Topic families are disjoint. The unit for uncertainty estimates is the family. There are zero independent speakers, human raters and audio samples.

Use verbatim as input. For each output, compute minimum character Levenshtein distance to the alternatives divided by each reference length. Preserve case and punctuation. Compare the ordered digit runs with the first alternative separately. Report means and counts by language. A digit match can still omit a condition. Failure on empty output counts. Score only final text with this protocol. Prefixes are illustrative causal targets. No timing or speech recognition claims follow. The schema uses Unicode character offsets with exclusive ends, mandatory reference text and a forbidden distractor quantity. All reviews are automated.

The original synthetic rows are dedicated under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/), including modification, training and redistribution rights. Keep the benchmark out of training for honest comparisons. No third-party source text, weights, private cases or recordings are included.

Rebuild with [the source](https://github.com/davi-1337/nexo-model/tree/e07d238264543179ea91d67edd7929a52ae1bc7e) and Python 3.12. Run `uv sync --locked` then `make fixtures` and compare the generated hash against SHA256SUMS. The scoring function is measure in lab.py. After local training and export, run `make bench FROZEN=<adapter SHA-256>` on Apple Silicon. The command checks the local snapshot before inference.
