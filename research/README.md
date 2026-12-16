# FonLume research

**[FonLume 4 paper](fonlume4/paper.md) · [PDF](fonlume4/paper.pdf) · [Results](fonlume4/results) · [Reproduction](../lab/fonlume4)**

The current release studies selective rewriting and speech adaptation in Portuguese and English. The [Fonlume 3 archive](../README.v3.md) and the earlier report below document prior systems.

## Fonlume 2 research report

![Fonlume](assets/fonlume.svg)

**13 December 2026 · Davi Antonio de Oliveira, Independent Researcher, Brazil**

A user says “A chamada começa às 14h15, quer dizer, 15h15 se o sinal voltar.” The editor needs to keep the condition, drop the abandoned time and avoid replying to the speaker. The released preview produces “A chamada começa às 15h15 se o sinal voltar.” On a different prompt the same raw weights changed eighteen percent to ten percent. The safer preview keeps that sentence unchanged and requests review.

The two public downloads contain small LoRA updates. Both require their specified base models. [Run on macOS](deployment-macos.md) or see the [public collection](https://huggingface.co/collections/davia1337/fonlume-2-6b1f2370f5980c9eeda17cfa).

## What worked

On 108 short, authored prompts, N2 produced 95 exact drafts. N1 produced 55. The [three-pass A100 run](results/nanbeige-n2-training.json) used the same examples as N1 with smaller batches and a higher learning rate. Against the earlier Qwen adapter, the observed advantage was seven matches, with a range spanning zero under paired resampling. On the same Mac the [lookahead decoder](results/nanbeige-n2-speed.json) reduced median time from 533 to 291 ms, with identical strings on all 108 items. This measures text generation with a ready model.

| System | Preserved clean / 60 | Exact edits / 48 | What limited it |
|---|---:|---:|---|
| Copy | 60 | 0 | No repairs |
| Bounded E4 | 60 | 9 | The candidate set lacks many valid responses |
| Qwen G1 | 50 | 38 | Sometimes answers a question |
| Nanbeige base | 35 | 2 | 39 capped generations under the short prompt |
| Nanbeige N1 | 48 | 7 | Six capped generations |
| Nanbeige N2 | 56 | 39 | Six number or condition flags |
| N2 with CLI review rules | 60 | 28 | Declines eleven correct edits, three wrong edits remain |

We scored raw trimmed generations before the cap fallback, apart from the last row. The final review rules followed inspection of failures. A clean test of those rules needs new scenarios. [Full protocol and limitations](evaluation-protocol.md).

## What failed

The speech update changed a Roman numeral to its word form on Portuguese readings. English word errors did not change. Both S3 adapters discarded punctuation. The [unmodified six-bit speech backbone](large-results.md) remains the reference choice. Neither model earned automatic insertion. We did not measure time from key release to accepted text, compare against a proprietary app on these recordings, establish human preference or enter an official leaderboard.

The [smaller 2.23 GB editor](results/nanbeige-n2-eval.json) had higher development character error. The 2.49 GB runtime keeps the output projection in eight bits. The [reward experiments](reinforcement-learning.md) did not consistently improve the bounded editor. No reward training is claimed for either A100 release.

## Public transfer

N2 matched 57 of 102 UtterMark messages. On Dictation Cleanup it matched only 28 of 190 edits. On the 407 English oral transcripts from AASR-Bench, only two of 353 changed references matched exactly. The model bypassed 139 long or unsupported inputs. This text comparison cannot be reported as the official audio and judge score. [Counts, coverage, scoring and commands](evaluation-protocol.md#external-text-stress-tests).

## Reproduce and challenge the results

| Question | Evidence |
|---|---|
| Where are the models? | [Release pins](release.json), [license analysis](licensing.md), [installation](deployment-macos.md) |
| Which data were used? | [Overview](datasets.md), [audio sources](../lab/speech/DATA.md), [text sources](corpus-card.md), [overlap checks](corpus-audit.md) |
| How were experiments chosen? | [Registry](experiment-registry.md), [training](training-methodology.md), [hardware and actual cost](hardware-and-costs.md) |
| Can I repeat the GPU jobs? | [Speech](../lab/linux/cohere/README.md), [editing](../lab/linux/nanbeige/README.md), [CPU and CUDA ranker kit](../lab/linux/README.md) |
| What was the prior work? | [Literature](literature-review.md), [BibTeX](references.bib), [leaderboard snapshot](state-of-the-art.md), [architecture comparison](architecture-comparison.md) |
| Why another test? | [Internal review](internal-review.md), [next experiments](roadmap.md) |

This is an engineering report. OpenAI Codex (GPT-6) assisted with research, code, training, evaluation, checks and writing. The project name and prior names are explained in [identity](identity.md). There is no independent peer review or claim of novel foundation architecture.
