# Paired audiobook test

[readings_test.py](readings_test.py) compares unadapted Cohere Transcribe 2 with one full-strength S7 or S8 checkpoint. Use the complete official test partitions of [MLS Portuguese](https://huggingface.co/datasets/facebook/multilingual_librispeech/tree/2e83e61823b4c47dcbcb1980bb88601274127609/portuguese) (871 clips) and [LibriSpeech test-other](https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/other/test) (2,939 clips). The decoder and text normalization are specific to this project. These figures are unsuitable for leaderboard comparisons.

Use Python 3.11+, the [S7 data environment](S7-DATA.md) and the [FLEURS evaluation environment](FLEURS.md). Keep the original training scripts alongside the runner. Fetch both locked shards once. CPU preflight accepts the original corpus folder or the matching training output. Run each inference job with one visible CUDA GPU, separate directories per study and at most 48 recordings per batch.

```sh
python readings_test.py --fetch
python readings_test.py --locale pt --training /workspace/corpus --preflight
python readings_test.py --locale en --training /workspace/corpus --preflight
CUDA_VISIBLE_DEVICES=0 python readings_test.py --locale pt --training /workspace/s7output --out /workspace/official_s7
CUDA_VISIBLE_DEVICES=1 python readings_test.py --locale en --training /workspace/s7output --out /workspace/official_s7
```

Use `--data` to override `/workspace/official` and `--base` to override `/workspace/cohere`. For S8, change both the training and output directories. The runner checks the training report, script, manifest, base files and adapter digest. It rejects training ID or PCM overlaps and reports exact normalized transcript matches and compact matches ignoring spaces. Keep every test recording, including repeated wording. Speaker codes are local to each corpus and cannot establish identity.

The audio pipeline matches S7 PCM16 conversion without training filters. The frozen [FLEURS decoder and scorer](fleurs.py) share encoder states between both arms, use a known language, verbatim punctuation prompt and greedy decoding capped at 192 new tokens per chunk. Scoring uses NFC, case folding and word-character runs joined by spaces. WER divides total word edits by reference words. CER counts spaces in normalized strings. Capped and empty outputs count toward both rates.

The final locale JSON includes timing, coverage, overlap counts, paired outcomes and hashes. The accompanying local JSONL retains source codes and paired per-recording counts for resampling, without hypotheses or transcripts. Group by reader for a reader-level bootstrap. These recordings measure read speech. They cannot establish spontaneous dictation quality or independence from base model training.
