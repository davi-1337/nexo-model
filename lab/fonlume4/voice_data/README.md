# FonLume 4 voice training data

This directory contains a reproducible **row selection for ASR adaptation**. The public ledger stores source rows and checksums. Audio, transcripts, speaker names, participant IDs, local recordings and evaluation answers stay out of the release.

## Composition

| Split | Speech | Clips | Hours | Speaker information |
| --- | --- | ---: | ---: | --- |
| Train | PT-BR, MLS audiobooks | 1,775 | 7.694 | 5 estimated Brazilian readers |
| Train | PT-BR, FLEURS | 273 | 0.977 | Unavailable |
| Train | English, AMI headset | 1,742 | 2.270 | 20 participants |
| Train | EN-US, FLEURS | 306 | 0.905 | Unavailable |
| **Train** | **Both languages** | **4,096** | **11.846** | **2,048 clips per language** |
| Dev | PT-BR, FLEURS | 64 | 0.237 | Unavailable |
| Dev | EN-US, FLEURS | 64 | 0.172 | Unavailable |

The training split is balanced by clip count. Portuguese accounts for 8.671 hours and 116,831 of the 155,818 unprefixed target tokens. English accounts for 3.175 hours and 38,987 tokens. A loss averaged over target tokens gives Portuguese about three quarters of the weight. For equal weight per utterance, average each masked sequence loss before averaging examples. The development split consists of 64 paired FLEURS prompts recorded separately in both languages. It is drawn entirely from upstream training data. Use it to choose checkpoints. Report generalization on independent benchmarks.

## Rebuild

Run from this directory with Python 3.12 and [uv](https://docs.astral.sh/uv/). The builder fetches 5,841,085,869 bytes anonymously from pinned public revisions. Allow about 10 GB of temporary storage. No GPU or network credentials are required.

~~~sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m unittest -v test_pack
.venv/bin/python pack.py build --fetch --raw /tmp/fv4/raw --out /tmp/fv4/pack
.venv/bin/python pack.py verify --out /tmp/fv4/pack
~~~

Omit `--fetch` when the raw inputs already exist. The builder checks input lengths and SHA-256, resolves only the upstream training rows listed in [index.jsonl](index.jsonl), decodes selected clips and checks each target and waveform against the ledger. The reference environment used Python 3.12.16, libsndfile 1.2.2 and the packages in [requirements.txt](requirements.txt) on Apple silicon. A decoder that rounds Opus samples differently will fail the PCM checksum. Preserve the validated PCM via FLAC when moving to a different training host.

`pack.py compress --out DIRECTORY` writes `audio.flac`. Transfer that file and the two JSONL manifests privately. On the destination, run `python pack.py unpack --out DIRECTORY` alongside this directory's `sources.json` and `index.jsonl`. Unpacking needs only NumPy and SoundFile. The command verifies every recovered clip before replacing `audio.pcm`.

## Format

- `audio.pcm` contains signed, little-endian 16-bit mono audio at 16 kHz. The training split comes first, followed by development.
- `train.jsonl` and `dev.jsonl` have one target per line. Each row has `id`, `split`, `language` (`pt` or `en`), `locale`, `source`, `normalized`, `offset`, `samples` and `sha256`. Both positions and lengths are measured in **samples**. The byte range is `[2 * offset, 2 * (offset + samples))`. The row hash covers that byte range.
- In the public ledger, `asset` names a locked input and `row` is the zero-based Parquet row or corresponding FLEURS TSV row. `text_sha256` covers the exact UTF-8 target. The clip ID is a truncated PCM digest. A source row locator can lead back to the public original. Do not treat these identifiers as an anonymity guarantee.

## Selection and limitations

1. The only eligible inputs are the twelve training assets in [sources.json](sources.json). Matching takes place against previous manifests and evaluation references before selection. Inputs are excluded by original recording ID, shared FLEURS prompt ID, available PCM digests and normalized target text. Text checks ignore case, punctuation, whitespace and combining marks. A second check rejects pairs that share a word trigram and score at least 92 on RapidFuzz's normalized Indel similarity. A 128-bin median energy signature rejects near-identical envelopes at Hamming distance up to seven where prior fingerprints exist and throughout the pack.
2. References used for exclusion include both languages of FLEURS validation and test, 62,111 Tarsila-ASR rows, EdAcc validation and test, LibriSpeech clean and other validation and test, MLS Portuguese dev and test plus its one-hour and nine-hour subsets, and the archived S6, S7, S8 and earlier speech manifests. Reference text is used solely to reject overlaps. The [audit](audit.json) records actual comparisons against available evidence. It cannot rule out pretraining overlap, speaker overlap, paraphrases or all near-duplicate recordings.
3. Candidates require 2–25 seconds, at least four words and three distinct words, 4–25 transcript characters per second, and a lossless tokenizer round trip with 3–160 unprefixed Cohere BPE tokens. A coarse contact-information pattern removes some risky rows. Clips must be finite, have mean squared amplitude of at least 0.00001, at most 0.2% near-full-scale samples, and enough energy in at least 32% of 40 ms windows.
4. FLEURS retains source casing and punctuation and requires agreement with the normalized label. Each parallel prompt stays on one side of the split. AMI is restricted to [the simulated product-design scenario](https://groups.inf.ed.ac.uk/ami/corpus/scenariomeetings.shtml). The participants speak spontaneous English with mixed accents, including second-language English. MLS is read speech. Portuguese selection relies on an estimated accent label, never a citizenship claim. MLS and AMI are lowercased and supply lexical targets. They do not provide full punctuation supervision.
5. A seeded hash sets order within speakers. MLS candidates are capped at 1,200 per speaker per shard before decoding. Remaining places after FLEURS selection are filled in speaker rounds. FLEURS does not expose sufficient speaker metadata to prove speaker independence of the development set. This corpus is narrow in Brazilian speaker diversity and contains no spontaneous Brazilian Portuguese meetings. The automated filters do not establish perfect transcript fidelity. No manual review of every recording was performed.

The full rebuild from an existing source cache took 31.35 seconds on the reference Mac. Decoding the compressed transport and comparing all 1,411,723,004 bytes confirmed that it reproduces the PCM exactly. This measures data preparation only.

The locked selection is reproducible without downloading any evaluation material. [curate.py](curate.py) and [audit.py](audit.py) document the original selection and independent second pass. Rerunning them requires the original exclusion archive, including local experiment manifests and text-only exclusion files. The public builder never loads that archive. Counts, source hashes, selection seed and tokenizer digest are in [summary.json](summary.json).

## Credits and licenses

All three source corpora are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This selection filters recordings and labels, normalizes whitespace and text, converts waveforms to PCM and assigns local splits. Preserve these credits and identify changes when reusing material.

- Conneau et al., [FLEURS](https://huggingface.co/datasets/google/fleurs), Google. Brazilian Portuguese and U.S. English training recordings. [Paper](https://arxiv.org/abs/2205.12446).
- Pratap et al., [Multilingual LibriSpeech](https://www.openslr.org/94/), Facebook AI. Portuguese audiobooks from LibriVox. [Training files](https://huggingface.co/datasets/facebook/multilingual_librispeech). The [BRSpeech per-speaker accent estimates](https://github.com/freds0/BRSpeech-Dataset/blob/131ac8e0505a4d9487a77bb582ea2652976c81bd/resources/accent_por_locutor.csv) were used to keep only speakers with an estimated Brazilian majority of at least 95%. The estimates are excluded from the ledger.
- Carletta et al., [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/), AMI Consortium. [Individual headset microphone recordings](https://huggingface.co/datasets/edinburghcstr/ami) from research participants in simulated product-design meetings. [License](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml).
