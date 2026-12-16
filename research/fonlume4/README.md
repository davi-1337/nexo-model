# FonLume 4 research report

**[Read the paper](paper.md) · [Download the PDF](paper.pdf) · [Run the demo](https://github.com/davi-1337/fonlume-3-demo) · [Models and data](https://huggingface.co/collections/davia1337/fonlume-4-6b2096cc96a09ce3b5ced3a5)**

This technical report asks when an editor should touch a dictated message. The main result is mixed. Updating both passes of the recurrent editor lowered the development objective. In English, exact edits and preservation improved against our earlier C4 system. A few long inputs suffered severe omissions. We added a post-generation verifier after analyzing those errors. A separate acoustic update did not demonstrate consistent improvement over the frozen speech model.

| Question | Evidence |
|---|---|
| Which recurring update was selected? | [Training histories](results/edit-training.json) and [selection](results/edit-selection.json) |
| Did the editor improve on English dictation? | [Paired Dictation Cleanup results](results/dictation-cleanup.json) and [failure analysis](../../lab/fonlume4/diagnostics) |
| How sensitive is character distance to extreme failures? | [Paired count analysis](../../lab/fonlume4/diagnostics/distance.md) and [sensitivity ranges](results/character-distance.json) |
| How much did the omission check change? | [Fit and cutoff](results/verification-training.json) and [exploratory protocol](../../lab/fonlume4/preservation) |
| Did improvement transfer to bilingual inputs? | [Synthetic transfer results](results/transfer.json) |
| How was the acoustic model chosen? | [Both runs](results/voice-training.json) and [selection](results/voice-selection.json) |
| How did speech quality change? | [FLEURS](results/fleurs.json), [read speech](results/audiobooks.json), [conversation](results/conversation.json) and [sensitivity analysis](../../lab/fonlume4/speech_analysis) |

## Reproduce the paper

From the repository root, Python 3.11 or later verifies the numeric columns of all six tables against the released JSON files. The checks also cover development selections, source hashes for the verifier and release pins. They do not rerun inference.

```sh
python3 research/fonlume4/verify.py
uv run research/fonlume4/render.py
```

The second command rebuilds the PDF and both vector figures. It uses the standard Times New Roman and Arial fonts on macOS, or the Liberation 2 fonts on Linux. Line breaks may differ with fonts. The [laboratory notes](../../lab/fonlume4) describe training, test preparation and scoring. The [release manifest](../release.json) records the Hub revisions.

Davi Antonio de Oliveira is the responsible human author. The requested AI collaboration credit appears in the paper with a disclosure. This is an independent technical report. It has not undergone peer review.
