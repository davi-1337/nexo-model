# Fonlume 3

Local dictation in Portuguese and English. **Field S8** transcribes speech with Cohere Transcribe 2. **Context C4** turns the transcript into a draft with Nanbeige4.3-3B. We froze both base models and trained small LoRA adapters. The Mac demo shows the original and the edit together.

> **Heard**  “Se tiver vaga, reserva para terça, perdão, quinta de manhã.”<br>
> **Edited**  “Se tiver vaga, reserva para quinta de manhã.”

The speaker changed Tuesday to Thursday. The editor kept the condition about availability. This example came from a synthetic Portuguese voice on a Mac.

[Run the local demo](https://github.com/davi-1337/fonlume-3-demo/tree/01f35f5) · [Eight adapters and four datasets](https://huggingface.co/collections/davia1337/fonlume-3-6b1f40ce71bfb89b06122bc1) · [Pinned releases](research/release.json) · [DizFIO and Fonlume 2](HISTORY.md)

## Try it on Apple Silicon

```sh
git clone https://github.com/davi-1337/fonlume-3-demo.git
cd fonlume-3-demo
git checkout --detach 01f35f5
uv run --locked demo.py
```

[uv](https://docs.astral.sh/uv/getting-started/installation/) installs the Python environment. A clean setup downloads 4.61 GB of verified model files. Press **Enter** to record and again to finish, or try a synthetic voice with **Testar exemplo**.

## How the editor evolved

We replayed all 374 English inputs from [Dictation Cleanup](https://github.com/AbhishekBarali/dictation-cleanup-dataset/tree/a587a62960bc40b24c717c2524d03062c9208ffa) with the same scoring rules. A loss flag means the draft omitted a word shared by the source and reference.

| Adapter | Training change | Clean kept / 184 | Exact edits / 190 | Loss flags / 374 ↓ |
|---|---|---:|---:|---:|
| [C1 Compose](https://huggingface.co/davia1337/Fonlume-3-Compose-3B) | Continued Fonlume 2 with 319 authored examples | 49 | 23 | 256 |
| [C2 Refine](https://huggingface.co/davia1337/Fonlume-3-Refine-3B) | Mixed edits with clean copy examples across 2,912 rows | 122 | 47 | 82 |
| [C3 Scale](https://huggingface.co/davia1337/Fonlume-3-Scale-3B) | Added 102,400 synthetic pairs to C2 | 113 | 43 | 92 |
| [**C4 Context**](https://huggingface.co/davia1337/Fonlume-3-Context-3B) | Returned to C2 and added 577 longer entries plus 320 joined examples | **138** | **47** | **65** |
| [C5 Field](https://huggingface.co/davia1337/Fonlume-3-Field-3B) | Continued C4 with 194 simulated conversational pairs and copy controls | 134 | 46 | 73 |

**Why C4 ships in the demo.** It kept 16 more clean messages than C2 with the same number of exact edits. C5 fixed two more disfluencies than C4 but triggered eight more loss flags. The benchmark author's flow-ft predictions still scored better at 164, 90 and 36. These repeated CUDA tests share fictional personas with training and cannot establish Portuguese or Mac performance. [Results by category and length](https://huggingface.co/davia1337/Fonlume-3-Field-3B/blob/main/benchmarks/c5-public.json)

## How speech changed

[S6](https://huggingface.co/davia1337/Fonlume-3-ASR-2B) tested 512 FLEURS readings. [S7](https://huggingface.co/davia1337/Fonlume-3-Robust-2B) started fresh with [128.13 hours of audiobooks](https://huggingface.co/datasets/davia1337/Fonlume-3-Readings-128h). [S8](https://huggingface.co/davia1337/Fonlume-3-Field-2B) continued S7 with 992 FLEURS readings and 512 MINDS-14 telephone requests, reaching **132.47 hours**. The Portuguese telephone examples were European Portuguese.

| Matched test | Base word errors | S7 | S8 |
|---|---:|---:|---:|
| NURC-SP, 100 Portuguese clips on Mac | 132 | 128 | 127 |
| EdAcc, 32 English turns in one call on Mac | 58 | 59 | 63 |
| FLEURS, 919 Brazilian Portuguese clips on CUDA | 624 | 625 | 626 |
| FLEURS, 647 US English clips on CUDA | 530 | 534 | 527 |

S8 made five fewer errors on the São Paulo sample and five more on the English call. All six reading comparisons against the base included zero in their 95% intervals. The demo showcases S8 as an experiment. Keep the base as a control and check names, numbers and negations. [Evaluation details](https://huggingface.co/davia1337/Fonlume-3-Field-2B#read-speech-on-nvidia-rtx-5090) · [Mac measurements](lab/asrbench/results/s8-transfer.json)

[Data recipes](lab/field/) · [Speech training](lab/linux/cohere/) · [Editor training](lab/linux/nanbeige/) · [Earlier research](research/README.md) · [Credits](research/licensing.md)

Davi Antonio de Oliveira, independent researcher in Brazil. OpenAI Codex assisted with implementation, research, training, evaluation and writing.
