# FonLume 4

Two experimental models for dictation in Brazilian Portuguese and English. **ASR 2B** transcribes the recording. **Edit 3B** decides whether to keep the transcript, rewrite it or suppress it. The demo lets you compare both texts and replay the same recording through the original speech model.

> **Heard** “Se tiver vaga, reserva para terça, perdão, quinta de manhã.”<br>
> **Edited** “Se tiver vaga, reserva para quinta de manhã.”

The speaker changed the day and kept a condition. This example was recorded with a synthetic Portuguese voice on a Mac.

**[Hugging Face collection](https://huggingface.co/collections/davia1337/fonlume-4-6b2096cc96a09ce3b5ced3a5) · [Local demo](https://github.com/davi-1337/fonlume-3-demo) · [Paper](research/fonlume4/paper.md) · [PDF](research/fonlume4/paper.pdf) · [Reproduction guide](lab/fonlume4)**

## Try it on Apple Silicon

Use a Mac with [uv](https://docs.astral.sh/uv/getting-started/installation/). The demo repository keeps its earlier name. Its main branch runs FonLume 4.

```sh
git clone https://github.com/davi-1337/fonlume-3-demo.git
cd fonlume-3-demo
uv run --locked demo.py
```

Press **Enter** to start and stop a take. The first run verifies or downloads 4.80 GB of model files. **Try example** works without a microphone. The interface shows the edits, the selected action and sampled coefficients from the actual weights. [Instruções em português](https://github.com/davi-1337/fonlume-3-demo/blob/main/docs/portugues.md).

## What improved

On the public English [Dictation Cleanup](https://github.com/AbhishekBarali/dictation-cleanup-dataset/tree/a587a62960bc40b24c717c2524d03062c9208ffa) held-out suite, the new editor preserved more correct inputs and fixed more flawed ones than our previous C4 release. A small number of long inputs lost most of their words. Counting affected messages alone understated the damage.

| Editor | Exact edits / 190 ↑ | Unchanged / 184 ↑ | Word-loss warnings ↓ | Missing occurrences ↓ |
|---|---:|---:|---:|---:|
| C4, prior release | 47 | 138 | 65 | 1,126 |
| FonLume 4, always rewrite | 76 | 119 | 111 | 3,952 |
| FonLume 4, routed | 66 | 163 | 67 | 2,229 |
| **FonLume 4, routed and checked** | **64** | **164** | **58** | **290** |
| flow-ft, published outputs | 90 | 164 | 36 | 292 |

The routed system missed the original limit of 65 warnings. We added the omission check after seeing the failures. It returned the source for eleven drafts. This exploratory replay reduced missing occurrences by 87% and cost two exact edits. A legitimate paraphrase can also trigger a warning. The published flow-ft outputs still have 26 more exact edits than the checked system. The new model used BF16. Earlier and external outputs came from their original runs. The Mac demo uses quantized MLX bases.

On 144 short synthetic Portuguese, English and mixed-language cases, the checked editor preserved 70/72 clean messages versus 66/72 for C4. Both corrected 54/72 exactly. [Paired measurements](research/fonlume4/results) · [Error analysis](lab/fonlume4/diagnostics) · [Character distances](lab/fonlume4/diagnostics/distance.md) · [Omission check](lab/fonlume4/preservation).

## What did not improve reliably

We evaluated unedited speech recognition on **10,671 distinct test recordings**, with additional noisy views of 1,566 FLEURS recordings. Lower word error rate is better.

| Evaluation | Clips | Frozen base | FonLume 4 |
|---|---:|---:|---:|
| FLEURS Portuguese | 919 | 2.897% | 2.934% |
| FLEURS English | 647 | 3.644% | 3.679% |
| MLS Portuguese | 871 | 3.375% | 3.378% |
| LibriSpeech test-other | 2,939 | 2.944% | 2.914% |
| NURC-SP, shard 0 | 3,654 | 12.324% | 12.391% |
| EdAcc, validation shard 5 | 1,641 | 15.314% | 15.320% |

![Paired WER changes and 95% intervals on six recording sets](research/fonlume4/figures/speech.svg)

Every paired interval includes zero. The noisy FLEURS target also went unmet. The last two rows cover specific shards with the language supplied to the recognizer. They cannot establish a ranking on the complete corpora. [Acoustic results](research/fonlume4/paper.md#8-recognition-results) · [Uncertainty and outliers](lab/fonlume4/speech_analysis).

## How we built it

- **[Edit 3B](https://huggingface.co/davia1337/FonLume-4-Edit-3B)** keeps Nanbeige4.3-3B frozen and shares dense key and value offsets across its two passes. We compared rank-eight adaptation, truncated gradients, independent updates per pass and shared updates with pass dropout. The selected run used 7,550 training pairs. [Training curves](research/fonlume4/figures/loss.svg).
- **[ASR 2B](https://huggingface.co/davia1337/FonLume-4-ASR-2B)** updates query and value projections in eight decoder cross-attention blocks of Cohere Transcribe 2. The selected clean-only run used 4,096 clips totaling 11.846 hours. Variation in accents, microphones and background noise is limited.
- **[Contrast](https://huggingface.co/datasets/davia1337/FonLume-4-Contrast)** pairs similar requests with different intentions. **[Cadence](https://huggingface.co/datasets/davia1337/FonLume-4-Cadence)** adds spoken formatting and self-corrections. The **[Voice Index](https://huggingface.co/datasets/davia1337/FonLume-4-Voice-Index)** identifies source rows and hashes so recordings can stay with their providers.

Three short runs on eight A100 SXM4 GPUs cost USD 9.991 in reported rental charges including transfers and interruptions. This excludes local work and base pretraining. The paper explains what was recovered, repeated or excluded.

## Verify and cite

```sh
python3 research/fonlume4/verify.py
uv run research/fonlume4/render.py
```

The first command uses Python 3.11+ and the release logs to check the article tables without loading a model. The second rebuilds the PDF. [Release revisions](research/release.json) · [Citation](CITATION.cff) · [Credits](NOTICE) · [License](LICENSE).

Earlier work remains available in the [Fonlume 3 archive](README.v3.md), the [Fonlume 2 report](HISTORY.md) and the [original model lab](README.v1.md).
