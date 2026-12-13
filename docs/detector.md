# Is there anything to edit?

I tried a separate question before showing an English transcript to a rewriter. Given only the input, can I tell whether it needs a change? This is a source-only logistic regression. A row is positive if the intended text differs from the input. Withholding the proposal requires no access to the intended answer. [GECToR](https://aclanthology.org/2020.bea-1.16/) uses a bias toward keeping text and sentence-level confidence. My experiment uses a whole-utterance binary decision instead of predicting individual token operations.

I used the same [licensed training rows and persona split as C](cleanup.md). The Dictation Cleanup Dataset by Abhishek Barali, copyright 2026, is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I derived lowercase token features, local n-grams, punctuation, repetition and editing signals from the text. I filtered terms occurring fewer than three times in training. The 36,616 fitted coefficients stay local.

I fixed a 95% clean retention target before looking at validation scores. I fitted 2,714 rows and set the cutoff at the upper 95th percentile of clean validation scores, 2.156285. It kept 240 of 252 clean rows and permitted an edit on only 125 of 371 rows requiring one. This caps the number of possible fixes before a generator has seen any text.

|374 upstream tests|Kept /184|Corrected /190|Damage flags /374|
|---|---:|---:|---:|
|C|179|12|4|
|C with detector|184|3|1|
|First proposal|158|26|32|
|First proposal with detector|183|10|5|
|D|136|38|65|
|D with detector|172|21|25|

These are paired comparisons of saved text under the same grader. The gate lost nine correct edits to preserve five more clean messages with C. It cannot recover a missed edit. This experiment used the known aggregate results of C to choose a question. I froze the detector before re-evaluating. The evaluation set has been reused.

On the frozen [D output](d.md), the same cutoff saved 36 clean messages and suppressed 17 correct edits. There were still 25 damage flags. This is a separate experiment. The public D adapter contains no detector.

After the [external setup](../external/README.md) and [C run](cleanup.md), use the locked environment. The last command also requires the [D run](d.md).

```sh
uv run --locked --offline python detect.py
uv run --locked --offline python -m unittest test_detect
uv run --locked --offline python score_detector.py .local/external/DizFIO_C.jsonl .local/external/Ungated.jsonl
uv run --locked --offline python score_detector.py .local/d/heldout.jsonl
```

The detector SHA-256 is `14ac9dcd32db21380e963c0769f0ec4d10efe02d8f98887661744e45d1d6c17d`. The CLI rejects a different file. Each decision reads only the input and candidate strings. No IDs, categories, personas, acceptable answers or benchmark labels become features.
