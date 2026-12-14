# English AASR diagnostics

How much does the editor change transcription error against a clean reference? This local experiment covers all 407 English recordings at the [frozen AASR-Bench revision](https://huggingface.co/datasets/Andrew0425/AASR-Bench/tree/802577d4ee1424653b0152e9e37b7b4a1fa5efbf). It yields descriptive error rates. The [published protocol](https://arxiv.org/html/2607.28175v1) uses a Gemma-4-31B-IT rubric judge on both English and Chinese. Do not compare these diagnostics to that leaderboard.

## Access and privacy

Review the [dataset notice](https://huggingface.co/datasets/Andrew0425/AASR-Bench#license-and-provenance), [Hub terms](https://huggingface.co/terms-of-service) and [authors’ evaluation instructions](https://github.com/AnXMuy/AgenticASR/blob/main/experiments/README.md) before downloading. The public Hub supports benchmark use. The dataset card states no independent data license and asks for rights, provenance and privacy review before redistribution. This workflow uses the normal public download route for private research only. Keep the entire local cache private. Share only aggregated statistics. No training, remote inference or redistribution of examples is part of this protocol.

## Reproduce

From the model repository root, use the sibling demo’s Python 3.12 environment. Preparation is offline by default. Add `--fetch` once to retrieve missing public files after reviewing terms.

```sh
py=../fonlume-3-demo/.venv/bin/python
dir=lab/fonlume4/aasr
"$py" -B "$dir/test_aasr.py"
"$py" -B "$dir/corpus.py" --fetch --workers 4
"$py" -B "$dir/run.py" --demo ../fonlume-3-demo --cache /absolute/demo-cache --run final
```

The cache mode calls the demo’s offline verifier. For unpublished local checkpoints substitute `--models /path/to/models.json` for `--cache /absolute/demo-cache`. Supply a trusted JSON object mapping `speech`, `s8`, `editor` and `c4` to absolute directories for the voice base, voice adapter, editor base and editor adapter with router. Local fingerprints bind a run to those files. They give no assurance about third-party provenance.

Use `--limit 2` for a smoke test. Repeat without that flag to finish the same run. The runner saves one anonymous, checksummed count file after each example. Code, dependency or model changes require a new run label. The full report appears at `.local/v4/aasr/runs/final/report.json`. A partial run writes only `partial.json` for its prefix. No decoded strings enter these files.

## Reading the report

| System | Prediction | Reference |
| --- | --- | --- |
| oral_clean | Supplied oral transcript | Clean |
| edit_oral_clean | Editor applied to oral transcript | Clean |
| asr_clean | English recognition | Clean |
| edit_asr_clean | Editor applied to recognition | Clean |
| asr_oral | English recognition | Oral |

The first four rows measure editing fidelity. The final row isolates recognition. Raw exact match and character error rate retain punctuation, whitespace and case. Word error rate uses case-folded Unicode word tokens matching `\w+`, as in [the original evaluator](../../../external/evaluate.py). WER and CER divide total Levenshtein edits by total reference units. Macro rates average per-example ratios. Rates are fractions. Negative paired changes in WER or CER favor editing. The copy baseline has 54 exact matches, 7,264 word edits over 20,158 reference words and 38,641 character edits over 106,219 characters.

The overall report uses 10,000 paired percentile bootstrap replicates over eight `voice_id` groups, seed 20261214. The draws retain all cases of each sampled group. Eight groups give limited precision. Voice labels may mix synthesis and human performances. The paper reports 16.36% manual recording across both languages. The English proportion is unknown. Single-reference edit distance penalizes valid paraphrases. It cannot establish semantic fidelity.

## Integrity checks

Both manifests and each WAV must pass the original SHA-256 locks. Streamed RIFF lengths are bounded by the file’s byte count. Input is mono signed PCM16 at 24 kHz, resampled to 16 kHz float32 with SciPy polyphase filtering. The 407 files total 8,493.37 seconds. The native engine receives every sample, including all 44 clips beyond 35 seconds. The legacy 40 clips are reported separately from the remaining 367. The original text probe covered all English cases.

The optional `"$py" -B "$dir/audit.py"` requires the private local training archive. It checks both reference strings against 12 training and development manifests, including the 7,550-row extended editor set. The local audit found zero raw, normalized or near matches at four-word shingle Jaccard ≥ 0.85. It found zero matching PCM16 hashes where available and zero energy-envelope matches within seven bits of 128 against the 4,096 voice training and 128 development clips. Unknown pretraining data, transformed audio, partial overlaps and paraphrases remain possible.
