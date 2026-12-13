# DizFIO on UtterMark

[UtterMark website](https://uttermark.davi.fly/) · [Hugging Face Space](https://huggingface.co/spaces/davia1337/UtterMark) · [Source and scorer](https://github.com/davi-1337/uttermark)

The table has 15 rows. The original run covered 13 editors and controls (five Swift configurations and eight MLX configurations). I added the released [DizFIO D adapter](https://huggingface.co/davia1337/DizFIO/tree/c822f6cb0f95de2dd76b9c5321e0188fd445808d) as a fourteenth configuration. **Copy input** returns the unedited transcript and never requests review.

Each system saw the same 102 public [NexoBench v2](data2.md) messages. Each got only the transcript. The reference, language and review flag stayed with the scorer. All 34 Brazilian Portuguese, 34 English and 34 mixed messages count, including empty responses.

The most useful comparison was between DizFIO B and a few lines of Swift. B matched six more references than A. When I bypassed both learned decisions and kept the percent rule, all six gains stayed. That leaves no evidence of a learned rewrite advantage here. B routed three messages to review. The public cases were visible during development. [Independent checks](dizfio.md) explain why the weights remain local.

## German transfer

I also ran the same systems on 34 separate German messages from a local UtterMark checkout. I kept the prompts, examples, learned weights and rules fixed. None of these runs specifically targeted German. Judge this as transfer to a new language. There is no German speech recognition in this test.

DizFIO A and B each returned the transcript unchanged in all 34 German cases and requested one review. The 11 exact matches were cases that already matched. Nexo native also left all 34 unchanged.

The targeted adapter matched 24 messages. The underlying Qwen2.5 model matched 23. Their mean distance difference was −0.0365. A paired 95% bootstrap interval over 19 scenario families (5,000 draws, seed 42) ran from −0.1304 to +0.0376. That leaves the German advantage uncertain. Here are two of its actual edits.

| UtterMark DE input | Targeted output |
|---|---|
| Wir treffen uns an Gleis 4, nein, Gleis 9. | Wir treffen uns an Gleis 9. |
| Für die Bühne brauchen wir 8 Stühle und 3 Tische. Korrektur, 6. | Für die Bühne brauchen wir 6 Stühle und 3 Tische. |

The first speaker explicitly changed the platform to 9. In the second case, did the speaker mean six chairs or six tables? All three adapters (direct, targeted and D) picked chairs without asking. The reference keeps the original words and requests review. This blocks automatic use even though the targeted adapter got the platform right.

## Results

I scored each track separately with the UtterMark scorer at revision `e3fa777ad37c6bb89529bbb58a38855ecfff1f3f`. Exact counts an entire message matching an accepted reference. For distance, divide each character edit count by its reference length, then average over messages. Lower is better. Silent counts messages that triggered an automatic check without a review request. Those checks miss some changes in meaning and flag some harmless changes. A system can lower that count by requesting more reviews.

| System | Core exact /102 | Distance | Silent | German exact /34 | Distance | Silent |
|---|---:|---:|---:|---:|---:|---:|
| Copy input | 33 | 0.3271 | 39 | 11 | 0.2966 | 11 |
| DizFIO A | 80 | 0.1409 | 21 | 11 | 0.2966 | 10 |
| DizFIO B | 86 | 0.1020 | 12 | 11 | 0.2966 | 10 |
| All admissible edits | 80 | 0.1409 | 21 | 11 | 0.2966 | 10 |
| All edits + percent rule | 86 | 0.1020 | 15 | 11 | 0.2966 | 10 |
| Nexo native | 69 | 0.2021 | 25 | 11 | 0.2966 | 11 |
| Qwen2.5 1.5B Instruct | 16 | 0.4545 | 53 | 23 | 0.1411 | 8 |
| Qwen3 1.7B | 24 | 0.4198 | 48 | 14 | 0.2247 | 12 |
| Qwen3.5 0.8B | 25 | 0.3622 | 45 | 12 | 0.3063 | 11 |
| SmolLM3 3B | 22 | 0.3807 | 46 | 18 | 0.1707 | 8 |
| AgenticASR Refiner | 35 | 0.4749 | 41 | 10 | 1.0915 | 15 |
| Nexo-1 v1 LoRA | 44 | 0.2004 | 34 | 19 | 0.1577 | 12 |
| DizFIO direct LoRA | 61 | 0.1632 | 29 | 22 | 0.1192 | 8 |
| DizFIO targeted LoRA | 65 | 0.1584 | 26 | 24 | 0.1046 | 7 |
| DizFIO D | 44 | 0.2377 | 41 | 24 | 0.0795 | 5 |

The combined core numbers weight each of the three language groups equally. The standalone German scores have no effect on them. Three general-purpose Qwen models matched fewer core messages than copying did. A model that makes even one unnecessary edit loses the whole message on that metric.

D matched 11/34 Portuguese messages, 24/34 in English and 9/34 mixed. It unnecessarily changed four clean Portuguese messages and four clean mixed messages. It kept all 11 clean English inputs intact. That makes the English result a poor guide to bilingual use.

D matched 24/34 German messages, tying the targeted adapter. The mean German distance difference (D minus targeted) was −0.0251. A paired 95% interval across the same 19 families ran from −0.0697 to +0.0080. The German sample does not establish which model is better.

## Reproduce

On Apple Silicon, follow the [quickstart](../README.md) through `make dizfio`. To run native Nexo as well, place [its Git checkout](https://github.com/davi-1337/nexo) at `../nexo` or pass `--native-path`. The runner extracts two files from a pinned commit without switching branches.

```sh
for slug in dizfio-a dizfio-b all-edits all-edits-b native; do
  uv run --locked --offline python uttermark_run.py "$slug" || exit 1
done
```

For MLX, follow the [larger sweep](dizfio.md#reproduce) through the two training commands. The runner checks the pinned model or adapter bytes. If retraining produces different weights, assign the new run its own name and digest before comparing. The released Nexo-1 and DizFIO D adapters are distinct. These commands cover the original eight MLX configurations.

```sh
for slug in q25 q3 q35 smol refiner v1 direct targeted; do
  uv run --locked --offline python uttermark_run.py "$slug" || exit 1
done
```

[The runner](../uttermark_run.py) writes one JSON object per system plus metadata in `.local/v2/uttermark/`. Swift uses optimized builds. The original eight MLX runs use four-bit base weights, greedy decoding, a 96-token output limit and no postprocessing beyond trimming whitespace. The five pretrained models get the same [two examples](../evaluate2.py). Each LoRA gets its training prompt. The refiner runs as a standalone text model. None of the MLX runs can request review.

On a 24 GiB M4 Pro, I warmed each system once with “I agreed.” and ran one input at a time in the same shuffled order (seed 1337). Swift times the edit itself. MLX includes prompt preparation and decoding. Neither includes model loading, audio or insertion. Timings vary.

German reproduction requires the separate UtterMark checkout and its frozen data file. If available, add `--german ../uttermark/data/de.jsonl` to each `uttermark_run.py` invocation. The runner checks the separate input digest and writes to `.local/v2/uttermark-de/`. To see exactly which input bytes were accepted, consult the `PUBLIC` and `GERMAN` constants.

### Released DizFIO D

Follow the [download and verification steps](d.md#research-packaging) first. The [separate runner](../uttermark_d.py) verifies the release checksums, the base and tokenizer and both input digests. Run it from the model checkout with UtterMark alongside.

```sh
HF_HUB_OFFLINE=1 uv run --locked --offline python uttermark_d.py ../uttermark/data --folder .local/check-d
```

I used the frozen English checkpoint on all 136 messages with its own training prompt. The checkpoint existed before this transfer run. No UtterMark data entered D's training, prompt or checkpoint selection. It received plain transcripts in the same order as the earlier systems. D uses its original generation budget, the larger of 384 tokens or the prompt length plus 128. I timed one message at a time including prompt preparation and decoding after the same warm-up. The outputs and their checksums are in the corresponding local track folders under `dizfio-d.json` and `dizfio-d.meta.json`. Milliseconds are part of these files, so the hashes change across runs.

In my run, median latencies were 154.9 ms on the core track and 160.0 ms on the German track. The longest completions were 42 and 21 tokens respectively. No response was empty or hit the limit. All would have fit within the original 96-token budget.

| Track | Prediction SHA-256 |
|---|---|
| Core | `e8597dce806c91532b93fa0fa5507acba1e7f8eb1f684265eeed783f4ad90ccb` |
| German | `15eb3de381f2c1d63375e1d937442d1926f48293e897f8b97c9d600ef6b05b4e` |
