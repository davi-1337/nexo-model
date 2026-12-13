# DizFIO on UtterMark

I ran 13 editors and controls on the same 102 public [NexoBench v2](data2.md) messages. Each got only the transcript. The reference, language and review flag stayed with the scorer. All 34 Brazilian Portuguese, 34 English and 34 mixed messages count, including empty responses.

The most useful comparison was between DizFIO B and a few lines of Swift. B matched six more references than A. When I bypassed both learned decisions and kept the percent rule, all six gains stayed. That leaves no evidence of a learned rewrite advantage here. B routed three messages to review. The public cases were visible during development. [Independent checks](dizfio.md) explain why the weights remain local.

## German transfer

I also ran the same systems on 34 separate German messages from [UtterMark](https://github.com/davi-1337/uttermark). I kept the prompts, examples, learned weights and rules fixed. Neither LoRA training corpus targets German. Judge this as transfer to a new language. There is no German speech recognition in this test.

## Reproduce

On Apple Silicon, follow the [quickstart](../README.md) through `make dizfio`. To run native Nexo as well, place [its Git checkout](https://github.com/davi-1337/nexo) at `../nexo` or pass `--native-path`. The runner extracts two files from a pinned commit without switching branches.

```sh
for slug in dizfio-a dizfio-b all-edits all-edits-b native; do
  uv run --locked --offline python uttermark_run.py "$slug" || exit 1
done
```

For MLX, follow the [larger sweep](dizfio.md#reproduce) through the two training commands. The runner checks the pinned model or adapter bytes. If retraining produces different weights, assign the new run its own name and digest before comparing. The public Nexo-1 adapter is the only published LoRA here.

```sh
for slug in q25 q3 q35 smol refiner v1 direct targeted; do
  uv run --locked --offline python uttermark_run.py "$slug" || exit 1
done
```

[The runner](../uttermark_run.py) writes one JSON object per system plus metadata in `.local/v2/uttermark/`. Swift uses optimized builds. MLX uses four-bit weights, greedy decoding, a 96-token output limit and no postprocessing beyond trimming whitespace. The five pretrained models get the same [two examples](../evaluate2.py). Each LoRA gets its training prompt. The refiner runs as a standalone text model. None of the MLX runs can request review.

On a 24 GiB M4 Pro, I warmed each system once with “I agreed.” and ran one input at a time in the same shuffled order (seed 1337). Swift times the edit itself. MLX includes prompt preparation and decoding. Neither includes model loading, audio or insertion. Timings vary.

For German, clone UtterMark next to this repository and add `--german ../uttermark/data/de.jsonl` to each runner invocation. The runner checks the separate input digest and writes to `.local/v2/uttermark-de/`. To see exactly which input bytes were accepted, consult the `PUBLIC` and `GERMAN` constants.
