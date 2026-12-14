# How well does the editor know when to stop?

An editor can get every clean message right by copying the input. We measure edits and restraint separately. [The analysis plan](../protocol.md) defines the primary comparison. These tests take text as input and cannot measure microphone quality or transcription latency.

## Reproduce the checks

Run from the repository root with Python 3.12, NumPy and RapidFuzz. The reference environment used NumPy 2.5.5 and RapidFuzz 3.14.7. The scorers run on CPU. Only the first command needs network access once dependencies are installed.

```sh
ev=lab/fonlume4/evaluation
cache=.local/v4/evaluation
python "$ev/prepare.py" --fetch
python -m unittest discover -s "$ev" -v
python "$ev/overlap.py" .local/v4/text_data/train.jsonl .local/v4/text_data/dev.jsonl
```

The downloader verifies every external file against its pinned SHA-256 before use. The upstream scorers run as subprocesses. For an offline check of the bundled synthetic set, run `python "$ev/prepare.py" --suites transfer`. The two external regression tests need the downloads.

Pass only the `input` text from each `$cache/{dc,kanso,transfer}-inputs.jsonl` file to the frozen editor. Keep IDs for joining. Each predictions file needs exactly one row per ID, such as `{"id":"example","output":"Corrected text.","action":"edit"}`. Output must be a string. Include empty outputs, failures, and copies returned after an error. Extra fields are allowed. If present, `input` must equal the original string. The report includes counts for recognized routes, errors, fallbacks and truncations when supplied.

```sh
for suite in dc kanso transfer
do
  python "$ev/score.py" "$suite" \
    --run C4 "$cache/$suite-c4.jsonl" \
    --run V4 "$cache/$suite-v4.jsonl" \
    --out "$cache/$suite-results.json"
done
```

Use the actual prediction paths. Repeat `--run LABEL PATH` for extra systems. Set `--baseline LABEL` to compare against a different run. The tool adds copy-only and published controls, verifies complete coverage, and writes aggregate counts and paired intervals. Duplicate IDs, missing rows and mismatched inputs fail validation. Keep inference hardware, model revisions, instructions and token limits with the run record.

## Primary task

[Abhishek Barali's Dictation Cleanup](https://github.com/AbhishekBarali/dictation-cleanup-dataset/tree/a587a62960bc40b24c717c2524d03062c9208ffa) supplies 190 edits and 184 identity cases under CC BY 4.0. We use all 374 rows. The shorter 123-row release overlaps this set. This is an established test within this project, so repeated exposure limits claims about generalization.

* An exact edit matches the reference including whitespace. A clean copy must preserve every character.
* A word-loss warning means the result contains fewer instances of a word than both input and reference contain. The upstream English tokenizer lowercases text and extracts ASCII letters, digits and apostrophes. A valid paraphrase can trigger a warning.
* The code runs the [original scorer](https://github.com/AbhishekBarali/dictation-cleanup-dataset/blob/a587a62960bc40b24c717c2524d03062c9208ffa/scoring/score_comparison.py) and independently recounts exact edits, copies, warnings and missing words. It reproduces the published flow-ft outputs at 90 exact edits, 164 clean copies and 36 warnings. Long messages make truncation a material failure. Report any generation cap.

## Transfer tests

[BuilderHelm AI's Kanso Dictation Bench v1 (2026)](https://huggingface.co/datasets/BuilderHelm/Kanso-Dictation-Bench-v1/tree/f9aff97553f0db5152a8c2f4b3a07ac6c8f02bd1) covers 1,200 synthetic English formatting requests and 300 clean inputs. Its scorer collapses whitespace for exact match and keeps case and punctuation. The main word error rate averages the rates of individual rows. The report also includes corpus-weighted rates. Here word errors compare written edits against the target rendering. The benchmark expects particular formats for numbers, dates and fragments.

The upstream runs used a shared instruction, greedy decoding with thinking disabled, MLX and a 256-token cap. The published outputs reproduce 768 exact edits and 295 clean copies for Koi 1.0, and 835 and 296 for Satori 1.0. FonLume uses its own instructions unless a run explicitly states otherwise. A difference from these published results can reflect prompt, decoding, runtime or policy differences. The original prompt is saved as `kanso-prompt.txt`. The [license](https://huggingface.co/datasets/BuilderHelm/Kanso-Dictation-Bench-v1/blob/f9aff97553f0db5152a8c2f4b3a07ac6c8f02bd1/LICENSE.md) covers 350 BuilderHelm examples and transformation annotations under CC BY 4.0. Hugging Face source material from Smol-rewrite and Everyday Conversations retains Apache 2.0. Downloaded examples and upstream predictions stay in the local cache.

[The bilingual contrast set](transfer.jsonl) contains 72 paired scenarios written for this study by a separate AI agent. Each pair includes a self-repair and a clean message that should survive verbatim. Brazilian Portuguese, English and mixed-language messages each have 24 pairs, with four pairs per category covering quantity, timing, replacements, scope, uncertainty and restarts. This is an internal synthetic diagnostic with no human validation. Its [digest](transfer.sha256) and lexical checks were fixed before scoring.

* Exact matching tests each side independently. A pair counts as correct only when both outputs match exactly.
* Lexical matching applies NFC, case folding, apostrophe normalization and Unicode word tokenization. The separate anchor check looks for required phrases in order, allows listed variants and rejects stale wording. A missing anchor counts even when an alternative paraphrase could be valid.
* Retained-word loss compares word multiplicities. Extra words count occurrences beyond those in the reference. A lexical check can miss a change in meaning. None of these counts measures factual truth.

## Uncertainty and contamination

The `paired` section uses left minus right on the same items. An increase in exact matches is desirable. An increase in word loss is harmful. Multiply rate differences by 100 for percentage points. `words_lost` uses a mean count per item. `nced` is character Levenshtein distance divided by the longer string length, with zero for two empty strings. The counts of increases, decreases and ties show how much the systems disagree.

For each track we resample the observed clusters with replacement 10,000 times, recompute the row-weighted difference and report the 2.5th and 97.5th percentiles. The NumPy seed is 20261214. Dictation Cleanup has 44 persona labels overall and 42 on each track. The 66 rows marked unspecified form one large cluster. Kanso has 1,500 distinct group IDs. The bilingual set groups by scenario and stratifies by language. Shared synthetic templates can make these intervals too narrow. They quantify sampling variability conditional on these predictions. They omit training-seed variation and multiple-comparison adjustment.

[The overlap audit](overlap.json) compares both input and target against either side of the C4 and FonLume 4 training and development pairs. It checks exact strings, Unicode NFKC case-folded word sequences and set Jaccard similarity of at least 0.85 over four-word shingles. Shorter fragments use exact checks. Early screening found one empty-to-empty training pair. We removed that pair before fitting and kept the entire test. The final 5,136 training rows and 464 development rows share no complete pairs, identical inputs, normalized lexical matches or near-duplicates with any of the 2,018 test rows. The empty target for noise still coincides with an empty Dictation Cleanup string. The audit cannot exclude template reuse, paraphrases or exposure during base-model pretraining.

## Scope of the comparison

[AASR-Bench](https://huggingface.co/datasets/Andrew0425/AASR-Bench) provides English and Chinese recordings with rubric questions, and [GSR-Bench](https://arxiv.org/abs/2610.41292) assesses speech-grounded reformulation with semantic judgments. [DRES](https://github.com/mariateleki/dres) requires access to the Switchboard Treebank-3 transcripts. These text-only reports do not provide results on those protocols or establish a global ranking.
