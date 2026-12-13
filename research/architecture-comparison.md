# Choosing the recognizer and editor separately

**13 December 2026 · Fonlume 2 research.** Retain Nexo’s existing app path for daily use. The frozen Cohere Nano had the lowest word error rate in the S1 and S2 comparisons on book readings. The most conservative learned text candidate under the registered development rule is a small supervised lexical scorer. The two have separate evidence. Their joint speed, safety and utility in an installed application are unknown.

The high-value question is whether an editor can bypass already-correct text, repair more of the remaining cases and still preserve what the speaker intended. The first comparison below uses the same audio per system. The second uses typed synthetic messages. Mixing the two scores would conceal recognition errors and the difficulty of the intervening task.

## What happened here

Regenerate both tables and the [objective comparison](reinforcement-learning.md) from preserved aggregate JSON. The [reader](lit-measure.py) checks denominators, WER arithmetic and utility calculations and needs no weights.

```sh
python3 research/lit-measure.py
```

### Recognition on book readings

Each language has 100 clips. Portuguese uses four readers and 3,095 words, English 20 readers and 2,162 words. Times are p50 / p95 / p99 milliseconds of single-file processing in the corresponding evaluation harnesses. Inputs and reference counts match. Implementation paths and kernels differ. None of these columns measures time from key release to a write at the cursor.

| System | PT WER | PT ms | EN WER | EN ms |
|---|---|---|---|---|
| Whisper Tiny | 30.08% | 52.1 / 71.5 / 83.8 | 8.56% | 29.1 / 59.7 / 65.6 |
| Whisper Tiny with adapter | 35.61% | 67.7 / 88.6 / 101.1 | 10.87% | 34.3 / 73.6 / 96.6 |
| App Fast | 9.05% | 151.2 / 354.1 / 454.4 | 3.61% | 193.6 / 330.9 / 371.7 |
| Cohere Nano | 4.78% | 152.3 / 904.2 / 1349.2 | 1.94% | 94.3 / 528.5 / 1203.7 |
| Cohere Nano with adapter | 5.56% | 157.0 / 727.3 / 1898.5 | 2.13% | 88.7 / 491.6 / 1195.7 |

Data come from [Whisper Tiny](../lab/speech/results/holdout.json), [Fast](../lab/speech/results/app.json) and [Cohere Nano](../lab/nano/results/holdout.json). Fast selected the installed Portuguese recognizer on 86 of the 100 Portuguese clips, falling back to Small on 14. The English path ran Small. The S1 and S2 adaptation experiments used [the same 1,024 training readings](../lab/speech/results/setup.json), about four hours. The [Nano record](../lab/nano/results/latest.json) shares the manifest digest. Each comparison follows its own training protocol, including different update targets and learning rates.

* The [S1](speech-protocol.md) adapter changed 98,304 decoder parameters. Its paired reader intervals for added WER in percentage points were +4.20 to +6.86 in Portuguese and +0.67 to +4.01 in English. The [development ablation](../lab/speech/results/ablation.json) separates disabling a jointly trained path from training without it. Do not promote the S1 adapter.
* [S2](nano-protocol.md) used [131,072 trainable parameters](../lab/nano/results/pilot.json) in decoder cross-attention. It selected [step 128](../lab/nano/results/choice.json). Added WER intervals were +0.66 to +0.98 in Portuguese and −0.04 to +0.49 in English. Only four Portuguese readers support the interval. Several clips share a reader. This evidence contradicts a general gain from this update.
* On a previously examined [100-clip NURC-SP slice](../lab/nano/results/transfer.json), the same Nano adaptation reduced word edits from 135 to 128 out of 1,915 with fixed Portuguese. Automatic base recognition made 136. Treat the opposite direction as a hypothesis about domain or label conventions. A fresh conversational split and additional speakers are required.
* The [raw Nano probe](../lab/nano/results/holdout.json) returned “I'm not sure.” on one second of silence. The [transfer wrapper](../lab/nano/transfer.py) rejects buffers with peak amplitude at most one signed 16-bit step. Three zero buffers now produce empty strings by rule. This cannot establish safety on fan noise, faint speech or music. The quiet-speech and silence controls need to pass together.

The separately registered [S3 study](large-protocol.md) uses a 2B model, 256 training clips and the same regression readings. Its different protocol is outside this comparison.

The two-model evaluation processes report peak RSS of 555,139,072 bytes for the Tiny comparison and 2,352,365,568 bytes for Nano. An isolated estimate of model size or a comparison that holds both versions in memory cannot stand in for resident memory of the installed app.

### Editing on authored held-out texts

These 108 inputs comprise 36 messages in each of PT-BR, English and mixed language. The [bounded editor evaluation](results/edit-evaluation.json) and [Qwen3 evaluation](results/rewrite-test.json) use the authored test split. An exact match is only one approved rendering. “Wrong edit” counts changes on required-edit examples that equal neither input nor target. “Risk flag” is the narrow number or protected-marker diagnostic. The [registered utility](experiment-registry.md) subtracts four points for each changed clean message and one for every wrong edit.

| Editor | Kept /60 | Fixed /48 | Wrong edit | Risk flag | Utility |
|---|---|---|---|---|---|
| Copy | 60 | 0 | 0 | 0 | 0 |
| First permitted proposal | 60 | 18 | 2 | 0 | 16 |
| Selected lexical model | 60 | 9 | 0 | 0 | 9 |
| Contextual comparator | 60 | 12 | 0 | 0 | 12 |
| Qwen3 before tuning | 43 | 5 | 11 | 6 | -74 |
| Qwen3 with LoRA | 50 | 38 | 6 | 4 | -8 |

The first eligible proposal beat both learned selectors on this utility in the authored test. It also caused two wrong edits. The same policy had utility −45 on the [combined development set](results/edit-214.json) and caused 35 upstream damage flags on [374 public English examples](results/edit-evaluation.json), versus two for the selected scorer. The scorer preserved 182/184 public identities but fixed only 8/190. Never select the heuristic on the strength of the authored test after seeing it.

The [Qwen3-1.7B run](results/rewrite-state.json) trained 458,752 rank-8 adapter parameters on 999 examples. Its trained decoder fixed 15/16 Portuguese, 13/16 English and 10/16 mixed messages. It changed 5/20, 2/20 and 3/20 clean messages respectively. That pattern warrants evaluation in Review mode only. Test inference used [batch generation](../v2edit/rewrite.py), so dividing its 9.87 seconds by 108 would give throughput per item, not interactive latency.

## How the bounded candidate works

Given source $x$, the [proposal generator](../v2edit/actions.py) builds up to twelve distinct drafts $d_0=x,d_1,\ldots,d_{m-1}$. It preserves long input and screens protected forms, number changes and lexical ambiguity. With $m=1$, the [editor](../v2edit/model.py) returns immediately. Other cases compete against a fixed copy logit of zero. For a feature vector $f_j$ the non-copy score is a linear projection to 64 units, GELU and a scalar output. A softmax over valid choices selects a draft only if the highest probability reaches the configured threshold. This is a decision threshold, with no guarantee that its numerical value equals the probability of preserving meaning.

The lexical vector uses 512 hashed indicators. The contextual alternative appends three 384-dimensional means for the source span and its neighborhoods, obtained from one frozen [mmBERT-small](https://huggingface.co/jhu-clsp/mmBERT-small/tree/abc32620dd4f6ab06f5fbe905dc25f310618e09f) pass. The two heads contain 32,897 and 106,625 parameters. In FP32 their raw parameter storage is 131,588 and 426,500 bytes. The contextual path additionally requires the encoder. Changing the number of proposals changes softmax competition and can change the result even when existing logits stay fixed.

For $m$ choices with $d$ features, ranking takes $O(64md)$ multiply-accumulate work and $O(md)$ materialized input elements. This excludes regex search, generation of full strings and optional encoder work. The latter has a quadratic attention term in token length. The 510-byte source cap and token fallback keep this bounded but cost coverage. A 510-byte limit affects accented text sooner than pure ASCII. Compare matched meanings and publish bypass counts by language and length.

On [324 warmed text calls](results/edit-evaluation.json), 60 had alternatives and 264 bypassed scoring. The selected model took 0.033 / 0.209 / 0.315 ms at p50 / p95 / p99 across all calls. The contextual arm took 0.042 / 24.094 / 37.044 ms. Among calls with alternatives, median times were 0.162 and 20.835 ms. Object loading took 33.4 and 5,172.3 ms in this harness. Three passes repeat the same 108 prompts. Model loading, process startup and audio capture do not enter these per-call times. The selected and contextual checkpoints also differ in data arm and threshold. See [paired development grids](results/edit-214.json) to isolate architecture under matched training.

## Alternatives under the same constraints

These are engineering estimates unless linked to a run. The weight estimates count only dense values before metadata, embedding exceptions, activations, KV caches, intermediate buffers or allocator overhead. The relative energy hypotheses follow the amount and frequency of extra work. No direct energy measurements are available for these alternatives.

| Approach | Expected benefit and main error | Compute, memory and energy hypothesis | Apple implementation, training and maintenance |
|---|---|---|---|
| A. ASR then small generative editor | Resolves edits outside the proposal list. Free generation can alter names or invent a reply. | Autoregressive cost scales with output length. A nominal 1.7B int4 base starts near 0.85 GB. Repeated drafts raise energy use. | [MLX-LM](https://github.com/ml-explore/mlx-lm) research path tested. Needs a compatible native loader, prompt parity, target-only tuning and export checks. High maintenance. |
| B. ASR then rules | Fast, explicit provenance. Low coverage and fragile ambiguity handling. | No additional weights. String handling and regex dominate, with the lowest expected incremental energy. | Native [Swift editor](https://github.com/davi-1337/nexo/blob/0b32f60b9504c65689aba95d3de3bf1e8f882dd0/Editor.swift). No model training. Rule complexity rises with languages. |
| C. Direct speech to clean text | Prosody can disambiguate a restart. Discarding a repair cue too early is irreversible without audio. | Nominal 450M BF16 requires about 0.9 GB. One clean pass may save work. Paired verbatim decoding adds cost. | [Cohere Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) supports both modes offline. Current S2 tests verbatim only. Direct reformulation training is expensive. |
| D. Streaming recognition plus bounded refinement | Earlier previews and less work after release. A fixed horizon misses distant repairs. | An RNN-T caches prior state. At 600M FP16 the nominal floor is 1.2 GB before cache and editor. Continuous compute can cost more during long pauses. | [FluidAudio](https://github.com/FluidInference/FluidAudio/blob/main/Documentation/ASR/NemotronMultilingual.md) exposes native language prompts. Requires alignment and lifecycle tests. No joint result here. |
| E. Distilled specialist | Teacher knowledge can improve a smaller model. It can also transfer the teacher’s errors. | [TranscribePsy EU-sub](https://arxiv.org/pdf/2612.01891) reports a 212 MB Core ML build. Low expected device cost, expensive teacher passes in training. | [ANE build](https://huggingface.co/qvac/TranscribePsy-250M-EU-sub-coreml) is batch-only. Audit teacher labels and conversion parity. High training complexity. |
| F. Selective bounded scoring | Preserves clean text and skips inference when no action exists. Cannot recover an absent option. | See measured head sizes and active times above. Lower expected energy when most requests bypass inference. | CPU scorer tested separately in Python. A native implementation needs byte-for-byte feature and decision parity, including hashes. Moderate maintenance. |
| G. Source-linked retrieval and replay | Recover a late correction without regenerating unrelated clauses. A wrong antecedent can corrupt an owner or condition. | With $n$ retained spans and $k$ candidates, a simple scan is $O(n)$ plus $k$ rescoring calls. Keep an explicit retention limit. | Existing app handles narrow source links. General learned retrieval and rollback remain untested. Needs labeled antecedents, negative examples and invalidation tests. |

## What to test next

1. **Low cost, high information.** Compare the current proposal set with one bounded second pass on fresh development families. The [synthetic oracle](reinforcement-learning.md) demonstrates a possibility, not deployable selection. Keep copy and the first proposal as controls. Measure exact reachable targets, harmful reachable edits and time. Stop if increased coverage requires breaking identity or source protection. Count the memory used by distinct strings.
2. **Separate the recognizer from the editor.** Replay frozen Nano in both output modes with identical audio. Compare raw verbatim, built-in cleanup and verbatim plus the fixed editor. Include quiet names, a mid-word switch, Brazilian-accented English, repeated emphasis and restarts. Test language hints and automatic detection independently. Retain original sample counts and rejected outputs. Include German as a separate transfer arm.
3. **Cut latency before release.** Compare cached [Nemotron](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) to overlapping Whisper windows. The upstream model offers 80 and 160 ms tiers, but the checked [Core ML conversion](https://huggingface.co/FluidInference/Nemotron-3.5-ASR-Streaming-Multilingual-0.6b-CoreML/blob/a70b9d1c33594f1f4cf3f4eca9b4a0a8f44a9f59/README.md) starts at 560 ms. Its M5 Pro table lists 6.38% WER on FLEURS PT-BR and 9.43% on FLEURS US English at that tier. The [normalizer](https://github.com/FluidInference/FluidAudio/blob/main/Documentation/ASR/NemotronMultilingual.md) expands Portuguese digits. Keep a raw identifier check. Force a final partial chunk on release and include its cost.
4. **Test the delayed correction mechanism.** Compare K=1, K=3, full re-edit, retrieval without compatibility filters and retrieval with owner, date, unit, polarity and condition constraints. Add a gold antecedent diagnostic to distinguish retrieval from rendering failures. Include contradictory continuations sharing a prefix. Reject any system that uses future audio or preserves a stale repair when the source was overwritten. The comparison adapts prior work. Scientific novelty is unestablished.
5. **Only then scale training.** A teacher must first beat the student on the same examples without extra critical errors. Compare 7B, 14B and 32B teacher budgets separately. Dense int4 alone starts at 3.5, 7 and 16 GB respectively, before activations or KV cache. Start with one resident teacher and measure pressure on a 24 GiB Mac. Screen student classes around 100M for tagging, 250–300M and 450–500M for ASR, and 0.5B, 1B, 1.5–1.7B and 3B for generation. This is a search space, not evidence that larger models work better. Measure the change from teacher, student, exported model and installed artifact on the same messages.

## Training controls for a second round

The following comparisons are proposals. Keep the split manifest, language proportions and development rule fixed. Start with the no-update model, since both local ASR adapters lost on the reading test.

| Question | Intervention and control | Reason to stop |
|---|---|---|
| Does ordering matter? | Compare a [curriculum](https://arxiv.org/abs/2208.05782) based on initial loss with length buckets and a shuffled pass over the same examples. Track updates and actual audio seconds, including padding. | Discard a speed gain explained only by shorter batches or a loss on long inputs. |
| Which examples deserve annotation? | Inspired by [two-stage active learning](https://arxiv.org/abs/2406.02566), compare random draws, balanced speaker groups and uncertainty within groups at fixed annotation minutes. Use existing authorized speaker IDs. This simplified design omits learned speaker embeddings. | Reject a pool dominated by one speaker, language, transcription convention or unreadable recording. |
| Are the hard cases informative? | Mine disagreements between frozen recognizers on training audio. Check transcripts first. Pair real repairs with near-identical uses of the same words that must stay untouched. Compare ordinary supervision with an additional contrastive loss over these pairs. | Reject apparent gains from resampling mislabeled speech or changing clean prevalence. |
| Does a second teacher help? | [Yang et al.](https://arxiv.org/abs/2303.10917) train a transducer on teacher representations before supervised adaptation. Compare one teacher and two against the same student trained directly, charging both feature extraction passes. Add mixed PT-BR and English training versus language-specific updates at matched in-language hours. | Discard a transfer gain that depends on more in-language labels or harms the other language. |
| Does lower precision change words? | Compare post-training quantization with [quantization-aware training](https://www.isca-archive.org/interspeech_2022/ding22c_interspeech.html) only if the target runtime can execute the intended format. Measure export parity before and after mixed 4-bit and 8-bit weights. | Reject a smaller file if unsupported kernels inflate memory or a new critical substitution appears. |

## Measurement boundaries

Use batch one for the interactive path. Separate idle, cold startup, warm model, first partial, corrected draft, immediate release, release after a pause and one verified insertion. Keep p50, p95, p99, failures and review coverage together. On 5–30 s inputs, assess the research targets of median below 150 ms and p95 below 300 ms from key-up to insertion. Measure the full resident app against the 4 GB aspiration and report thermal state, swap growth, audio dropouts and joules per accepted message against an idle baseline. Test sustained use separately. No isolated timing above certifies those targets.

For Apple deployment, compare [MLX](https://github.com/ml-explore/mlx), [MLX Audio](https://github.com/Neywa-Labs/mlx-audio), [Core ML](https://apple.github.io/coremltools/docs-guides/source/quantization-neural-network.html), Metal through [whisper.cpp](https://github.com/ggml-org/whisper.cpp) and the installed [SpeechAnalyzer](https://developer.apple.com/videos/play/wwdc2025/277/) where available. Verify acceleration in a trace. A Core ML file alone does not establish ANE execution. Use Accelerate for CPU operations only after checking the profiler. Benchmark FP16, INT8 and INT4 at matched decoding settings, including the full converter. Only cache a prompt or KV prefix when its token IDs and source revisions are unchanged. [Speculative decoding](https://arxiv.org/abs/2211.17192) must recover enough verified tokens to repay a second model load. On short edits, skipping an entire call has a stronger prior.

Hold the experiment order and decision thresholds fixed in the [registry](experiment-registry.md). Keep measurements from separate studies separate. The project has yet to demonstrate a complete, low-energy, bilingual streaming path with a timed human acceptance advantage.
