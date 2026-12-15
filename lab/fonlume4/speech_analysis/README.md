# Speech diagnostics after checkpoint selection

The selected adapter is `clean`. This analysis revisits its paired counts and the alternative `voice` run after selection. It does not change the checkpoint, scoring rule or primary results.

## Sensitivity of the selected adapter

Differences are candidate WER minus frozen-base WER in percentage points. Negative values favor the candidate. The independent calculation recovered the reported word and character denominators, error totals and rates.

| Evaluation | Reference words | Net word errors | WER change | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| EdAcc validation shard | 28,909 | +2 | +0.007 | [−0.111, +0.085] |
| NURC-SP test shard | 47,243 | +32 | +0.068 | [−0.017, +0.150] |
| MLS Portuguese test | 31,796 | +1 | +0.003 | [−0.040, +0.061] |
| LibriSpeech test-other | 53,021 | −16 | −0.030 | [−0.065, +0.002] |

The FLEURS test comparison averages two corpus rates with equal weight. Portuguese has 21,471 reference words and English has 14,571. The change was +0.036 pp [−0.025, +0.101] on clean audio and −0.007 pp [−0.138, +0.090] at 12 dB. All six intervals include zero. These estimates establish neither improvement nor equivalence.

## What drove the EdAcc regression?

On 1,641 recordings across seven conversations, `voice` added 205 word errors relative to the base, a change of +0.709 pp [+0.111, +1.962]. Insertions increased by 205, deletions fell by 43 and substitutions increased by 43. One 4.96-second clip with six reference words accounted for 122 of the 205 net extra errors (59.5%). With this clip omitted, the excess was still 83 errors in 28,903 words or +0.287 pp [+0.093, +0.534]. Omitting any one entire conversation from the full analysis gave changes between +0.264 and +0.890 pp.

The selected adapter also changed the balance of errors. Its 23 fewer insertions and 25 fewer substitutions offset 50 more deletions. The 24 empty references contribute insertion errors to the numerator and no words to the denominator. Relative to 36 base insertions on these rows, each adapter added one. Counts cannot establish whether excess insertions arose from repeating a phrase, background speech or another mechanism.

The two adapters used the same Mac runtime revision. The base used a different revision. Comparing `voice` directly with `clean` gave +0.702 pp [+0.077, +2.018], or +0.280 pp [+0.065, +0.583] without the worst clip. The leave-one-out analysis is exploratory and the full evaluation retains every recording.

## Uncertainty and overlap

The EdAcc interval enumerates the exact empirical conversation-cluster bootstrap distribution using all 823,543 ordered resamples of seven conversations. The implementation weights equivalent count vectors by their multinomial multiplicity. Seven observed conversations still provide limited population evidence. The other intervals use 20,000 paired percentile resamples with seed 271828. The units are readers for audiobooks and prompts for FLEURS, with shared prompt weights across languages and stratification by availability. NURC-SP uses contiguous blocks of 50 rows because reader identities are unavailable. Blocks of 25, 100 and 200 rows also produced intervals crossing zero. These intervals quantify resampling uncertainty only. No multiplicity adjustment was applied.

The 4,224 training and development rows shared no exact 16 kHz PCM digest with either audiobook test or either conversational shard. For the audiobook check, archived input metadata matched the current locked source revisions, file digests, row counts, reader counts and sample totals. The five MLS training reader codes and ten MLS Portuguese test reader codes were disjoint. The 20 AMI contributors have no common identifier scheme with the test corpora. The FLEURS test had no training or development prompt overlap. That check compares prompt identifiers because the test and training waveform hashes use different numeric representations. These checks cannot establish speaker independence across corpora, absence of re-encoded duplicates or absence of base-model pretraining overlap.

## Audit procedure

Run from this directory with Python 3.12 and NumPy. The optional local overlap check also needs PyArrow, SoundFile and SciPy. Reproduction requires the original local count logs, locked public source cache and prior test inventory. The repository distributes code and aggregate findings only. Neither script downloads data or runs a speech model.

~~~sh
python -B -m unittest -v test_paired
python -B paired.py
python -B overlap.py
~~~
