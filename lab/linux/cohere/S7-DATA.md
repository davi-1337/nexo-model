# S7 bilingual speech inputs

[prepare_s7.py](prepare_s7.py) builds an interleaved speech training set from natural volunteer readings. The output target is **16,384 Portuguese and 16,384 English recordings**. The program allows 12,288 per language if there are too few usable pairs. Either outcome must exceed 100 hours of decoded audio before training. Only the completed build's `summary.json` establishes its actual hours, reader counts and exclusions.

## Sources and permissions

* Portuguese uses the training split of [Multilingual LibriSpeech](https://openslr.org/94/) by [Pratap et al.](https://www.isca-archive.org/interspeech_2020/pratap20_interspeech.html), [six Opus Parquet files](https://huggingface.co/datasets/facebook/multilingual_librispeech/tree/2e83e61823b4c47dcbcb1980bb88601274127609/portuguese). It has 37,533 candidate recordings. The [BRSpeech project at UFG](https://github.com/freds0/BRSpeech-Dataset/blob/131ac8e0505a4d9487a77bb582ea2652976c81bd/resources/accent_por_locutor.csv) supplies a classifier's majority label for each related reader. The label estimates a Portuguese variety. It does not establish a reader's nationality, residence or accent.
* English uses [LibriSpeech](https://openslr.org/12/) by [Panayotov et al.](https://www.danielpovey.com/files/2015_icassp_librispeech.pdf), [14 FLAC Parquet files from train-clean-100](https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/clean/train.100), with 28,539 candidates. The English recordings carry no Brazilian accent classification.
* Both collections come from LibriVox readings under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit the volunteers, authors and corpora, link the license and describe modifications on redistribution. Changes here include selection, decoding, optional resampling, PCM quantization, transcript normalization, filtering and interleaving. No endorsement by the readers, researchers or hosts is implied. Do not use these materials for speaker identification or cloning.
* Only the reference strings from the [FLEURS test tables](FLEURS.md) enter an exclusion set. No FLEURS recordings or reference strings are added to training. Exact normalized reference filtering cannot detect paraphrases or guarantee speaker separation. Earlier reading tests drawn from these same training partitions can overlap S7. Do not report those tests as independent holdouts.

## Reproduction

Use Python 3.11 or later, NumPy, PyArrow, SciPy and SoundFile with Opus and FLAC support. Copy the script and [source lock](sources_s7.json) to the same directory. Keep `/workspace/fleurs/pt_br.tsv` and `/workspace/fleurs/en_us.tsv` from the evaluation setup. The importer verifies their SHA-256 values and row counts. The first command downloads 8,941,880,707 bytes of training data and reader metadata using six anonymous transfers at most. The second runs offline. Use `--root`, `--fleurs` or `--workers` to override the defaults.

```sh
python prepare_s7.py --fetch
python prepare_s7.py
```

The lock records immutable dataset revisions and file lengths and SHA-256 digests returned by `HfApi.dataset_info(..., files_metadata=True, token=False)`. The reader CSV digest comes from the [speech asset lock](../../speech/assets.json). A retry checks complete files again. The preparation step independently checks inputs, then processes four row groups per job with 16 processes by default. Reserve space for the compressed inputs, temporary PCM and the final PCM together. A failed run must not be treated as a complete corpus.

## Sampling and layout

Normalize to lowercase NFC and keep internal English apostrophes. Compare references using the fourth TSV column, ignoring punctuation, spaces and apostrophes. Drop texts outside 5 to 480 characters or under three words. Shuffle each reader's candidates with seed 315 and cap them at 4,096 per Portuguese reader and 256 per English reader before decoding. Accept mono 16 kHz or convert 48 kHz using a polyphase filter. Keep 2 to 22 seconds, 3.5 to 30 normalized characters per second, finite samples with RMS at least 0.001 and at most 0.5% of samples at or above 0.999 absolute amplitude.

Sample by seeded round robin across readers, using the Portuguese readers labeled `pt_br` before other readers. Remove duplicate identifiers, identical normalized text keys and identical decoded PCM hashes. Alternate Portuguese and English clips. Different codec builds can affect PCM rounding. Check the output digests before claiming a bitwise reproduction.

* `audio.pcm` is private, headerless, little-endian signed PCM16, mono at 16,000 Hz. Read `2 * samples` bytes at byte position `2 * offset`. The `sha256` and `pcm_sha256` fields both hash those exact bytes.
* `train.jsonl` is the private training manifest. It includes normalized text. The `source` key names a file in the lock. The `row` field is the zero-based source Parquet row.
* `index.jsonl` preserves the same clip identities, ordering, offsets and checksums without transcripts. `summary.json` contains aggregate counts and integrity digests. Keep the downloaded files, training manifest, evaluation tables and PCM out of the release.

A local integration check used 100 rows from each corpus and verified the 200 segment offsets, PCM checksums and text-free index. This check alone does not establish the full build's duration.
