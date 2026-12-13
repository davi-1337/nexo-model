# From readings to conversational speech

13 December 2026. The [main speech corpus](../lab/speech/DATA.md) contains recordings from books. Volunteers' readings do not establish how often the recognizer misunderstands a hesitation, a rushed correction, a Brazilian pronunciation of English or a switch between languages. One separate conversational sample is now available locally. It has never been used for fitting, checkpoint selection or reporting a recognition score.

## English spoken with a Brazilian accent

[Sanabria et al., ICASSP 2023](https://arxiv.org/abs/2303.18110) collected conversations between friends and documented linguistic backgrounds. The [University of Edinburgh archive](https://datashare.ed.ac.uk/items/355c07b4-500d-4e80-8f12-225e646293c9) and [EdAcc card](https://huggingface.co/datasets/edinburghcstr/edacc/tree/d9ae7bd344f0562b766ec93ee5ce8f2f9568ce66) support using the material under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Credit the authors, link the license, describe changes and keep shared adaptations under the same license. This study isolates the audio and references from the CC BY corpus. It does not distribute the EdAcc material or reuse conversations for training.

An inspection of the six validation shards covered 9,848 entries. Exactly 96 carried the linguist-assigned accent category `Brazilian`. They all came from one participant in conversation C55. The [source schema](https://huggingface.co/datasets/edinburghcstr/edacc#data-fields) distinguishes the linguist's category from self-description and first language. We selected on that category alone. A second speaker in the same call contributes conversational context. That participant has the label `Latin`, which does not identify a second Brazilian speaker.

| Validation source | Raw turns | Outside duration range | Over cap | Kept | Seconds |
|---|---:|---:|---:|---:|---:|
| Brazilian accent | 96 | 54 | 26 | 16 | 129.79 |
| Conversation partner | 98 | 71 | 11 | 16 | 108.58 |

Keep the entire call together. These are 32 turns from a single session with correlated content, microphones and noise. A second participant cannot serve as a matched control for the effect of accent. Consent for independent follow-up, voice cloning or personal identification was not obtained here. Avoid exposing incidental conversational details. The partner's speech can overlap a marked turn. EdAcc includes transcription conventions for disfluencies and environmental events. A future scored run needs the [authors' scoring approach](https://groups.inf.ed.ac.uk/edacc/) and a second verbatim view. A user acceptance claim requires its own protocol.

### Rebuild on CPU

First build the [main corpus](../lab/speech/README.md#build-from-public-inputs) to enable overlap checks. From `nexo-model/lab/speech`, the first invocation permits the 676,041,286-byte source download. The second runs offline from that local copy.

```sh
uv run --locked python transfer.py --fetch
uv run --locked --offline python transfer.py
```

[transfer.py](../lab/speech/transfer.py) verifies the pinned fifth-index validation shard, selects the two speakers in C55 and converts their 32 kHz mono files to 16 kHz PCM with polyphase filtering. It keeps the first 16 eligible turns per speaker in source order. The same 2 to 21 s, energy, clipping, text-rate, PCM, envelope and text checks used for the main corpus apply before the cap. No overlap was flagged against 6,629 retained main files. Every selected waveform was reopened and compared sample by sample with the converted PCM. The manifest retains source row numbers, a pseudonymous speaker code, the common session group, the original reference and a separately normalized version. Every row is marked `training=false`.

The local directory `.local/v2/transfer/` has `manifest.jsonl`, `audit.json`, the source shard and 32 WAVs totaling 238.370 seconds. Recorded manifest SHA-256 is `4b1c27e076df0ff7e7fc7af83ddb8cc5fddba5bc631dca680bd780a5a8293cac`. No test shard was fetched. This is a data audit only.

A possible larger source is [COBAI / LINDSEI-BR](https://www.c-oral-brasil.org/english-site/cobai_lindsei_en.php). It specifically covers Brazilian learners speaking English. The source states CC BY-NC-SA 4.0, which carries a noncommercial condition and share-alike obligation. We have no verified rights for a general-purpose model release and did not include this source. A Brazilian learner sample also would not represent proficient bilingual engineers dictating technical notes.

## Spontaneous Brazilian Portuguese

| Source | Evidence and access | Use decision |
|---|---|---|
| [CORAA ASR 1.1](https://sites.google.com/view/tarsila-c4ai/coraa-versions) and [NURC-SP](https://huggingface.co/datasets/nilc-nlp/CORAA-NURC-SP-Audio-Corpus) | Both list CC BY-NC-ND 4.0. NURC-SP captures conversations in São Paulo. CORAA combines several genres, including prepared material. | Keep outside this training recipe and avoid distributing edited clips or references. Existing NURC-SP app comparisons from Tarsila are development evidence. |
| [MuPe life stories](https://aclanthology.org/2025.coling-main.407.pdf) | The authors describe 289 life stories and CC BY-NC-ND 4.0. The [GZ card](https://huggingface.co/datasets/nilc-nlp/CORAA-MUPE-ASR-GZ) shows CC BY-SA and a [separate metadata card](https://huggingface.co/datasets/sidleal/CORAA-MUPE-ASR) shows CC BY-NC-SA. Personal narratives add privacy concerns. | Excluded pending clarification of the exact release and scope of the audio and reference rights. |
| [TAGARELA](https://huggingface.co/datasets/freds0/TAGARELA#license) | Recorded podcasts include Brazilian and European Portuguese, automatic segmentation and transcription. The maintainers specify CC BY-NC-SA 4.0. | Excluded from open training and evaluation here. A future research study would need separate terms and a review of source consent, speaker recurrence and transcript accuracy. |
| [Mozilla Common Voice 27 Portuguese](https://mozilladatacollective.com/datasets/cmu5wui2w00e8nq07idithpm6) | The source describes scripted speech and CC0. Only a subset has a Brazilian variety label. | More readers could diversify the reading control, but script prompts do not fill the conversational gap. No authenticated acquisition performed. |
| [Tarsila-ASR](https://www.isca-archive.org/interspeech_2026/leal26_interspeech.pdf) | Aggregates multiple earlier test sources. A result on one overlapping shard cannot count as independent validation on both datasets. | Reserve for evaluation subject to upstream terms. No transfer training or record-level release. |

The clearest next comparison would hold speakers, microphone and intended facts constant while each speaker reads a script and then dictates the same message freely. Obtain explicit permissions separately for local evaluation, training and sharing. Include sentence repairs, identifiers, accented English and natural switches. Keep every recording from one speaker and all variants of one scenario on the same side of any split. Report errors by language and speaker, then have bilingual reviewers adjudicate names, numbers and what each correction refers to. No such human study has run.
