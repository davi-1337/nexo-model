# Bilingual readings, version 1

This is a supervised transcription corpus for reproducible local adaptation experiments. Every recording comes from a public LibriVox reading. The [asset lock](assets.json) lists 31 immutable downloads and SHA-256 digests including model files. See the [build instructions](README.md#build-from-public-inputs) and [recorded counts](results/corpus.json). The data stay in ignored local storage.

## Provenance and rights

* Portuguese comes from [Pratap et al., Interspeech 2020](https://www.isca-archive.org/interspeech_2020/pratap20_interspeech.html) via [MLS](https://huggingface.co/datasets/facebook/multilingual_librispeech/tree/2e83e61823b4c47dcbcb1980bb88601274127609/data/mls_portuguese). The [source license](https://openslr.org/94/) is CC BY 4.0. The recordings and references belong to the original Portuguese corpus. Its full population includes more than one Portuguese variety.
* The [BRSpeech project at UFG](https://github.com/freds0/BRSpeech-Dataset/tree/131ac8e0505a4d9487a77bb582ea2652976c81bd) publishes a [reader-level label file](https://github.com/freds0/BRSpeech-Dataset/blob/131ac8e0505a4d9487a77bb582ea2652976c81bd/resources/accent_por_locutor.csv). We retain only reader IDs with a majority `pt_br` label. The labels came from a classifier run on related CML-TTS material. They estimate a language variety without establishing birthplace, region or accent identity. No enhanced audio or generated transcripts from BRSpeech enter the corpus.
* English comes from [Panayotov et al., ICASSP 2015](https://www.danielpovey.com/files/2015_icassp_librispeech.pdf), [LibriSpeech](https://openslr.org/12/), via the [OpenSLR repository](https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/all). Its source license is CC BY 4.0. Training uses only shard zero of train.clean.100. English recordings do not carry a Brazilian accent label here.
* [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) permits sharing and adaptation with attribution, a license link and disclosure of changes. Preserve the source notices when distributing material. Changes here comprise selection, split assignment, FLAC decoding, metadata reduction, normalization and quality filtering. Volunteers contributed readings to LibriVox. We have no separate participant consent records or human adjudication. Individual volunteers have not endorsed this work. Keep the recordings out of speaker identification and voice cloning.

## Construction

| Language | Local partition | Read | Kept | Readers | Hours |
|---|---|---:|---:|---:|---:|
| Portuguese | Train | 1,339 | 1,334 | 16 | 5.691 |
| Portuguese | Development | 317 | 317 | 4 | 1.458 |
| Portuguese | Held out | 343 | 343 | 4 | 1.425 |
| English | Train | 2,039 | 2,036 | 19 | 7.291 |
| English | Development | 1,257 | 1,226 | 20 | 2.560 |
| English | Held out | 1,446 | 1,373 | 20 | 2.473 |

From 6,741 inputs the builder retained 6,629 recordings and 20.898 hours. The training pool has 3,370 examples and 12.982 hours. Each S1 language contributed 512 recordings, with seeded round-robin sampling over the available readers. Portuguese training has 10 books and English training has 47 chapters. The largest Portuguese source reader contributed 539 of the 1,334 available clips. Round-robin sampling limited any one Portuguese reader to 66 of the 512 selected. The small readers still contribute fewer clips.

Assign splits before filtering. Only source training partitions can become local training examples. The tuning and held-out readers come from source development partitions. Portuguese uses distinct sets of books as well as readers. English uses disjoint chapters and readers. An English book may span chapters. Related volunteers appearing under different corpus IDs cannot be ruled out. No upstream test audio entered this collection. Unknown base model pretraining overlap prevents a clean-room claim.

Require mono 16 kHz input and 2 to 21 seconds. Reject RMS below 0.001, over 0.5% of samples at or above 0.999 absolute amplitude, fewer than three words or text outside 4 to 28 normalized characters per second. Match NFC case-folded words. An exact PCM digest, energy fingerprint within seven bits of another 128-bit fingerprint, or character similarity of at least 92% with a shared word trigram excludes the later row. These inexpensive checks can both miss duplicates and exclude distinct readings. They compare the assembled pool only.

The duration and channel check removed 83, the text-rate check removed 20, envelope similarity removed eight and text similarity removed one. There were no further exclusions. All other source recordings outside the pinned shards fall outside the sampling frame. Speaker selection, literary vocabulary, archaic spellings and cleaner English audio limit transfer to dictation. Some labels contain historic spelling and transcription errors. The pipeline does not silently modernize those references.

## Files and scope

`manifest.jsonl` stores one record per retained clip. Schema 1 includes ID, language and locale basis, source reader and book or chapter group, partition, upstream split, verbatim source text, normalized reference, asset key, license, relative WAV location, sample count, PCM SHA-256 and energy fingerprint. The compressed English source calls its development split `validation.clean`. Here it maps to `upstream_split=dev`. Resolve `source` through the asset lock. `excluded.jsonl` stores one reason per dropped ID. `corpus.json` records denominators and digests.

The recorded manifest SHA-256 is `08f2c53bc78af3c4199f8653bfb32b766e7edfd734446ddd4a09aac5aecb8348`. Raw speakers in different corpora use separate ID namespaces. The data contain neither personal dictation nor synthetic audio. The [transfer study](../../research/speech-transfer.md) uses a separate directory and separate license.
