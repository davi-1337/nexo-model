# Which examples did the models see?

13 December 2026. The recognition studies pair public recordings with reading transcripts. The editing studies pair written inputs with one desired revision. No dataset here follows a speaker from audio through a human-approved final draft.

## Speech recognition

The [speech corpus](../lab/speech/DATA.md) retained 6,629 recordings from 6,741 candidates. Only 3,370 were eligible for training. Portuguese comes from MLS with a Brazilian Portuguese classifier label supplied by BRSpeech. English comes from LibriSpeech train-clean-100 and clean validation. The accent label is an estimate. English readers have no Brazilian accent label in this collection.

| Language | Eligible training clips | Development pool | Held-out pool | Scored development / held out |
|---|---:|---:|---:|---:|
| Portuguese | 1,334 | 317 | 343 | 24 / 100 |
| English | 2,036 | 1,226 | 1,373 | 24 / 100 |

The [builder](../lab/speech/corpus.py) separates source training from validation, splits validation by reader and checks book IDs in Portuguese and chapter IDs in English. It screens duplicate audio, similar signal envelopes and text overlap. Pretraining overlap is unknown. [S1](speech-protocol.md) and [S2](nano-protocol.md) used the same round-robin selection across readers, with 512 training clips per language. Both [S3 fits](large-results.md) used the first 128 per language. Later studies reused the reading evaluation sample.

Conversational checks used 100 NURC-SP clips and, for S3, 32 EdAcc turns from one English conversation. Only one participant had the Brazilian accent label. Neither source entered fitting or checkpoint selection. See the [collection audit](speech-transfer.md) and [subsequent scores](large-results.md).

## Text editing

The [strict corpus](corpus-card.md) contains 999 training pairs. They comprise 753 project examples, 95 SemFence examples, 111 FLEURS-derived examples and 40 Dictation Cleanup examples. The project-only training subset omits 246 pairs. Use the [rebuild instructions](corpus-card.md#build-and-verify) for the actual strict input.

* E4 compared strict training with 2,274 pairs after adding 1,275 English examples. Its combined development set contained 431 messages.
* G1 and N1 used strict training and 108 project development messages.
* All three used the same 108 project test messages in 24 scenario families, with 36 messages each in Portuguese, English and mixed language. These are authored scenarios. The [374-message English regression set](corpus-audit.md) has overlapping personas with E4's expanded data.

See [data rights](licensing.md), [training decisions](training-methodology.md) and [scoring](evaluation-protocol.md).
