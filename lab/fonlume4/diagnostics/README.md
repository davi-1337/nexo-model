# Where the editor fails

These post-hoc diagnostics use the same frozen predictions as the [editor evaluation](../evaluation). No model ran during the analysis. All comparisons pair identical case IDs, including empty inputs and fallbacks. The [aggregate counts](aggregate.json) contain no utterances or individual predictions.

The [character-distance follow-up](distance.md) counts individual insertions, deletions and substitutions. Its sensitivity analysis shows how one extreme external prediction reverses the ordering of two systems.

## Dictation Cleanup

| System | Exact edits / 190 | Exact copies / 184 | Rows with word loss | Missing token occurrences | Large losses |
|---|---:|---:|---:|---:|---:|
| C4 | 47 | 138 | 65 | 1,126 | 1 |
| FonLume 4 direct | 76 | 119 | 111 | 3,952 | 12 |
| FonLume 4 routed | 66 | 163 | 67 | 2,229 | 7 |

Routing restored 44 clean inputs that direct generation had changed. It also blocked ten correct edits, six in the 200–499 word band. On the 26 edit cases where the gate changed the output, copying removed seven loss warnings and left all 26 requested edits undone. This comparison holds generation fixed. Against C4, routed editing gained 30 exact corrections and lost 11. It gained 36 exact copies and lost 11, eight of which also triggered a word-loss warning.

| Input words | C4 edits | Direct edits | Routed edits | C4 copies | Direct copies | Routed copies |
|---|---:|---:|---:|---:|---:|---:|
| Under 50 | 30/80 | 38/80 | 34/80 | 60/73 | 43/73 | 59/73 |
| 50–199 | 8/40 | 14/40 | 14/40 | 30/40 | 25/40 | 38/40 |
| 200–499 | 7/40 | 17/40 | 11/40 | 32/45 | 32/45 | 43/45 |
| 500 or more | 2/30 | 7/30 | 7/30 | 16/26 | 19/26 | 23/26 |

We used the benchmark's length bands and pooled its four 800-plus cases into the last band. Routed preservation gains over C4 came from inputs of 50 words or more. Exact editing remained difficult at 500 words or more. Topic mix, repeated material and more opportunities for a single error can all affect exact matches. These strata cannot isolate a causal effect of length.

### Do word-loss warnings matter?

The official counter measures absent occurrences of words common to the input and expected draft, using the lower of their two counts. One warning can represent a lost repetition or most of a message. With a Unicode tokenizer that normalizes apostrophes, 60 of the 67 routed warnings still lacked an entire retained word type, six lost only multiplicity and one disappeared. One additional case appeared under Unicode tokenization. Paraphrases can also change word types.

We flagged losses of at least 20 retained occurrences and at least half of the retained count. Seven routed cases met this exploratory criterion and contributed 1,863 of 2,229 missing occurrences (83.6%). C4 had zero warnings on those same seven cases, although it matched the full reference on only three. With the same 20-token minimum and a 25%, 50% or 75% cutoff, the corresponding counts were 8, 7 and 6 for routed generation versus 6, 1 and 0 for C4.

Four of the seven routed outputs consisted entirely of a strict suffix of the reference after Unicode tokenization. In the largest loss, a duplicate-sentence repair required retaining 833 tokens. The output contained only the last 51. The decoder emitted an end-of-sequence token on every direct FonLume 4 case. The recorded end token rules out a hard stop at the generation limit in this example. The evidence does not establish why it stopped.

## Bilingual Transfer

| System | Exact edits / 72 | Exact copies / 72 | Rows with word loss |
|---|---:|---:|---:|
| C4 | 54 | 66 | 15 |
| Original dropout, direct | 57 | 63 | 18 |
| Original dropout, routed | 57 | 67 | 14 |
| FonLume 4 direct | 57 | 66 | 18 |
| FonLume 4 routed | 54 | 70 | 14 |

The tie at 54 exact edits hides eight gains and eight regressions against C4. Six regressions involved restarts. The gate restored four clean drafts but vetoed three correct restarts, one each in Portuguese, English and mixed language. Copying preserved the retracted material on all three. On scope edits the routed model matched four of twelve references. Seven of its 14 warnings across both tracks involved scope, and ten of the 14 lacked at least one annotated anchor. Two warnings passed the ordered-anchor and stale-content checks. These checks support some genuine omissions but cannot certify semantic correctness.

Transfer contains 72 synthetic pairs with inputs of 6–21 whitespace-delimited words. It gives little evidence about long dictation. The earlier dropout run and the extended run also differed in training duration and minibatch order. Their comparison cannot isolate the contribution of additional examples.

## Replay

From the repository root on the machine holding the evaluation caches, run the following CPU-only checks.

```sh
.venv/bin/python -B lab/fonlume4/diagnostics/diagnose.py
.venv/bin/python -B lab/fonlume4/diagnostics/test_diagnostics.py -v
```

The script verifies pinned SHA-256 hashes, complete coverage, matching reference and evaluation inputs, and the keep-or-edit route for every recorded candidate. `direct` uses the same generated continuation before the router's decision. `drop` denotes the [earlier checkpoint](../extension-study.md). The [Transfer scorer](../evaluation/transfer.py) supplies Unicode tokenization and anchor tests. Five tests can run without local predictions. The sixth compares a fresh aggregation to the saved report. The severity thresholds are descriptive and were chosen after inspection. No labels informed model selection in this analysis.
