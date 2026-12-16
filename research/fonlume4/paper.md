# FonLume 4

**Selective editing of Portuguese and English dictation**

Davi Antonio + GPT 6.3 ASTRA

Independent research • Brazil • December 2026

## Abstract

A dictation editor can improve a correction score by rewriting aggressively and still make a message less reliable. We study this trade-off with a two-pass language model and a separate speech recognizer. On 374 public English examples, a learned routing decision preserved 163 of 184 clean messages and corrected 66 of 190 flawed ones exactly. The previous editor preserved 138 and corrected 47. The new system also lost nearly twice as many shared word occurrences. Seven examples accounted for 83.6% of these omissions. A small verifier designed after this observation reduced the count from 2,229 to 290, at the cost of two exact corrections. In a separate 144-example bilingual diagnostic, the routed editor preserved four more messages but made no net gain in exact edits. For recognition, neither of two dense cross-attention updates met the specified robustness target. We release model offsets, data recipes, scoring code and paired results.

## 1. A retraction is a decision

“Tuesday, sorry, Thursday” requests one final choice. “Tuesday or Thursday” leaves both available. The words that distinguish these meanings may be shorter than the text an editor can safely copy. Preserving the rest of the message is part of the task.

We study three decisions. First, does updating both passes of a recurrent backbone lower a development objective? Second, when does a learned copy decision prevent or create errors? Third, can a cheap lexical check detect a draft that silently drops part of the message? We evaluate acoustic changes separately so that an editor cannot hide recognition errors.

> **Research finding.** Counting affected messages alone concealed a severe failure. Two more messages triggered a warning, yet the number of missing word occurrences rose by 1,103.

[Code and measurements](https://github.com/davi-1337/nexo-model/tree/main/research/fonlume4) · [Models and data](https://huggingface.co/collections/davia1337/fonlume-4-6b2096cc96a09ce3b5ced3a5) · [Local demonstration](https://github.com/davi-1337/fonlume-3-demo)

**Authorship.** Davi Antonio de Oliveira, Independent Researcher, Brazil, is the responsible human author. GPT 6.3 ASTRA is the requested project credit for AI collaboration. OpenAI Codex, based on GPT-6, assisted with research, engineering and writing. This technical report has not undergone peer review.

<!-- page -->

## 2. Editing a transcript in two passes

### 2.1  Related work and design

Grounded generative recognition distinguishes reformulation from literal transcription [1]. A system that sees several ASR hypotheses can learn to choose or rewrite one [2]. Our editor sees a single text hypothesis without acoustic probabilities. It cannot reconstruct a name reliably if the recognizer never produced it.

Looped transformers reuse weights across depth. The base model already repeats its stack [3]. We investigate how to apply an update across those repetitions. Zhu et al. identify a late-loop bias in low-rank adaptation and study dropping complete applications of the update [4]. Ekbote et al. examine when individual passes specialize [5]. We compare shared offsets, pass-specific offsets and a partially frozen first pass while holding the number of forward passes constant.

### 2.2  Dense offsets and routing

Nanbeige4.3-3B traverses 22 physical blocks twice, with 44 independent key and value caches. We freeze the base. In blocks 10 through 21, indexed from zero, we add a full 1,024 by 3,072 matrix to each key and value projection. This yields 24 matrices and 75,497,472 trainable entries. A three-class linear head adds 9,219 weights and biases.

For example i and pass p, the projection in the masked fit is

> **y = W x + (m(i,p) / 0.85) ΔW x**<br>
> The mask is a Bernoulli draw with probability 0.85. At evaluation the multiplier equals one.

All updated layers and both projections share that draw within a pass. The other pass receives an independent draw. A masked update does not skip the backbone. Backpropagation passes through both traversals using activation recomputation. The rank-eight control adapts the same projections using two low-rank factors [6].

The decision head reads the normalized final prompt state. It returns the original string, an edit or an empty string. Suppression requires a probability of at least 0.85. Below that threshold, editing requires a strict lead over both alternatives. All other decisions copy the source. An unfinished generation or a blank draft on the edit path prompts review and preserves the input.

This separates a whole-message decision from token generation. Running the same trained model with and without the routing decision measures the effect of the decision at inference. Both paths share training, so the comparison cannot isolate the training effect of the auxiliary loss.

<!-- page -->

## 3. Training data and optimization

### 3.1  Paired text

We held out complete families of fictional scenarios and four personas from the public training file of Dictation Cleanup [7]. We removed duplicate or conflicting inputs and checked normalized text, spans and near matches across splits. The three evaluation suites contributed no training pairs. Their availability during earlier research, and possible exposure during base pretraining, limit claims of independence.

| Source | Training | Development |
|---|---:|---:|
| Dictation Cleanup training file | 2,986 | 340 |
| NexoCorpus v3 | 753 | 0 |
| Fonlume 3 Messages and Field Messages | 441 | 0 |
| FonLume 4 Contrast | 956 | 124 |
| Original total | 5,136 | 464 |
| Cadence, training only | 2,414 | 0 |
| Expanded total | 7,550 | 464 |

**Table 1.** Pairs after filtering. The expanded mixture contains 4,775 edits, 2,755 unchanged messages and 20 empty targets. Source versions and licenses are documented in the [text recipe](https://github.com/davi-1337/nexo-model/tree/main/lab/fonlume4/text_data).

A development failure motivated Cadence. A spoken request for a line break remained visible in an otherwise formatted draft. We added 1,207 Portuguese and 1,207 English examples, including 612 copies. Related prompts distinguish literal references to layout, formatting commands and successive changes of mind. These examples were authored and generated with AI assistance. No independent human ratings are available. We restarted from the base and kept the development data unchanged. The larger mixture also changes step count and minibatch order.

### 3.2  Objective

For each example, a sequence alignment marks inserted and replaced tokens plus the token following a deletion, including the end token. Marked target tokens receive weight six. Others receive weight one. The weighted token cross-entropy is divided by the sum of weights within the example. We multiply this normalized loss by 0.30 on clean copies and by one otherwise. A separate three-class cross-entropy contributes 0.18 times its value on every example. Each live example then contributes equally.

We used AdamW, weight decay 0.01, gradient clipping at one, warmup and cosine decay. Peak rates were 0.000022 for dense offsets, 0.00015 for the low-rank factors and 0.0014 for the head. We used eight A100 SXM4 GPUs, length buckets, BF16 backbone execution and seed 4199. We evaluated after 0.5, 1, 2 and 3 epochs. The minimum mean development objective selected the checkpoint, with earlier steps winning exact ties.

<!-- page -->

## 4. Which updates benefit from recurrence?

The first two fits stopped gradients at the boundary between the two passes and used different parameter budgets. Four exploratory fits followed before we scored the external outputs. Every original-data fit used 5,136 pairs and the same development set.

| Fit | Parameters | Best step | Dev loss | Route accuracy | Seconds |
|---|---:|---:|---:|---:|---:|
| Rank eight, truncated | 0.80 M | 480 | 0.28397 | 78.9% | 81.0 |
| Dense, truncated | 75.51 M | 320 | 0.23468 | 83.6% | 89.2 |
| Second pass only | 75.51 M | 320 | 0.25463 | 83.0% | 88.7 |
| Shared, full gradient | 75.51 M | 320 | 0.21476 | 83.0% | 155.4 |
| Shared, pass dropout | 75.51 M | 480 | 0.19857 | 86.9% | 156.3 |
| Separate by pass | 151.00 M | 320 | 0.19862 | 85.3% | 160.9 |
| Expanded, first fit | 75.51 M | 420 | 0.19582 | 86.2% | 188.8 |
| Expanded, repeat | 75.51 M | 420 | 0.19614 | 86.0% | 190.0 |

**Table 2.** Seconds include optimization and development checks. Setup and data transfer are excluded. The last two rows use 7,550 pairs. Of the two expanded runs, only the repeat has a complete verified local checkpoint.

![Development objective at four checkpoints](figures/loss.svg)

**Figure 1.** Lower is better. The final two systems shown have different data volumes. Increasing exposure from two to three epochs slightly worsened the expanded development objective.

Propagating gradients through both passes reduced loss by 0.01992 relative to the truncated dense update. Pass dropout reduced it by another 0.01620. Separate matrices roughly doubled the parameter count for a difference of 0.00005 from shared dropout. This gap is smaller than the 0.00033 difference between repeated expanded fits. We have one seed and no estimate of variability across seeds. A causal advantage over a well-tuned LoRA baseline remains unproven.

<!-- page -->

## 5. Measuring edits and damage separately

The [analysis plan](https://github.com/davi-1337/nexo-model/blob/main/lab/fonlume4/protocol.md) required at least ten more exact corrections than C4, no loss of clean copies and at most 65 warnings. We scored all public English cases with the original Dictation Cleanup scorer [7]. We use the public flow-ft outputs as a stronger external reference.

| System | Exact edits / 190 | Copies / 184 | Warnings / 374 | Missing words |
|---|---:|---:|---:|---:|
| Copy everything | 0 | 184 | 0 | 0 |
| C4, earlier release | 47 | 138 | 65 | 1,126 |
| Direct generation | 76 | 119 | 111 | 3,952 |
| Routed, primary | 66 | 163 | 67 | 2,229 |
| Routed with check | 64 | 164 | 58 | 290 |
| flow-ft, external | 90 | 164 | 36 | 292 |

**Table 3.** Exact means character-for-character agreement. The check was designed after observing failures. It is an exploratory replay. Each model retained its own prompt. The C4 outputs were archived from the prior release. The current editor used BF16 greedy decoding on eight A100s. All 374 direct generations reached the end token. The 184 clean cases include one empty input.

A warning counts a message in which a word occurs fewer times in the prediction than in both source and reference. The last column sums missing occurrences over words and messages. The benchmark lowercases English words and keeps ASCII letters, digits and apostrophes. A paraphrase can trigger a warning even when it retains the intended meaning.

### 5.1  Where the decision helped

Relative to C4, routing gained 30 exact edits and lost 11. It recovered 36 clean copies and lost 11. Resampling paired personas 10,000 times gives a gain of 10.00 percentage points for exact edits, with a 95% interval of [3.70, 17.39]. Clean preservation rose 13.59 points [7.48, 20.88]. The warning rate changed by +0.53 points [−5.15, +5.10]. The primary system missed its warning criterion.

Against direct generation, routing preserved 44 more clean messages and vetoed ten correct edits. The three decisions optimize different costs. Copying every input wins the preservation column but performs no correction.

### 5.2  An end token does not imply a complete draft

We classified a loss as severe when at least 20 tokens and half the common token mass disappeared. Seven routed cases accounted for 1,863 missing occurrences. In four, the result was an exact lexical suffix of the reference. The worst kept the last 51 of 833 words. Normal termination rules out a hard decode limit as the immediate cause. It does not establish why the model omitted the beginning.

<!-- page -->

## 6. Detecting missing passages

### 6.1  A small second decision

After examining the failures in Section 5, we wrote a [separate analysis plan](https://github.com/davi-1337/nexo-model/blob/main/lab/fonlume4/preservation/README.md). Earlier work on ranking edits motivates a second decision after generation [8]. Our verifier uses only the draft and source. It cannot consult a reference at inference.

We trained a logistic regression on 7,530 nonempty training references and 26,896 damaged versions. For each eligible reference with at least eight words, deterministic corruptions remove the beginning, middle or end, or replace a span with neighboring material. Removed spans cover between one eighth and three quarters of the words. Sixteen features describe differences in length, vocabulary counts and contiguous gaps in a word alignment. We equalized total class weight, standardized on training data and used a ridge penalty of 0.001.

We set the cutoff at the 254th lowest score among the 255 nonempty genuine development edits, following a finite-sample order statistic convention [9]. A score above the fitted threshold (0.89746, rounded) returns the exact input for review. This rejected one genuine development edit and caught 789 of 1,596 artificial corruptions. Dependence between examples, prior use of the fold and distribution shift prevent a formal coverage claim.

### 6.2  Cost of intervention

On Dictation Cleanup the verifier blocked 11 routed drafts. It recovered one clean copy and sacrificed two correct edits. Missing occurrences fell by 87.0%, from 2,229 to 290. The checked path preserved as many clean messages as flow-ft but still made 26 fewer exact edits and triggered 22 more warnings. We chose the check for the demo because omission severity matters to a user. This decision was informed by the test, so it needs fresh confirmation.

A [secondary analysis](https://github.com/davi-1337/nexo-model/blob/main/lab/fonlume4/diagnostics/distance.md) counted the minimum character changes needed to match each reference. The checked system needed 3,297 in total, versus 8,933 for C4. This advantage survived removal of any single persona. One extreme external prediction dominated the flow-ft total. On the 190 messages needing an edit, flow-ft needed 1,161 operations and the checked system needed 2,707.

### 6.3  Bilingual transfer

| Language | C4 edits | Checked edits | C4 copies | Checked copies |
|---|---:|---:|---:|---:|
| Portuguese | 16 / 24 | 16 / 24 | 22 / 24 | 24 / 24 |
| English | 21 / 24 | 21 / 24 | 23 / 24 | 24 / 24 |
| Mixed | 17 / 24 | 17 / 24 | 21 / 24 | 22 / 24 |
| All | 54 / 72 | 54 / 72 | 66 / 72 | 70 / 72 |

**Table 4.** Frozen internal contrast pairs on the four-bit MLX base. The verifier did not change a routed result. Eight gains and eight regressions leave exact edits tied. Six regressions involved restarts. Direct decoding got 57 edits and 66 copies. Every example is short and synthetic. The 95% interval for the routed edit difference spans −11.11 to +11.11 points.

<!-- page -->

## 7. Acoustic adaptation

### 7.1  Data and supervision

We studied acoustic variation separately from editing. Work on clean and corrupted speech views [10] and evidence that adaptation can harm out-of-domain speech [11] informed the comparison. We froze Cohere Transcribe 2 [12] and added dense query and value offsets to eight decoder cross-attention blocks. The sixteen 1,024 by 1,024 matrices contain 16,777,216 trainable coefficients.

| Training source | Language | Clips | Hours |
|---|---|---:|---:|
| Multilingual LibriSpeech | Portuguese | 1,775 | 7.694 |
| FLEURS | Portuguese | 273 | 0.977 |
| AMI headset meetings | English | 1,742 | 2.270 |
| FLEURS | English | 306 | 0.905 |
| Combined | Both | 4,096 | 11.846 |

**Table 5.** Training sources [13–15]. We balanced clip counts. Duration, style and speaker diversity differ sharply. Five readers account for much of the Portuguese data. Twenty AMI participants took part in simulated meetings. Development adds 64 FLEURS utterances per language.

At each valid position the objective mixes KL divergence from a frozen clean teacher and cross-entropy against the written token. The cross-entropy weight is 0.40 for FLEURS. For the lowercased corpora it is 0.16 times the teacher probability of the reference when the teacher’s best token agrees with the reference. First positions, end tokens and disagreements receive zero cross-entropy weight in that branch. We average within recording before averaging over a minibatch.

The primary run presented clean, white-noise and smoothed-noise views. The control always presented clean speech. We used AdamW, a peak learning rate of 0.000015, three epochs, 32 clips per global batch and seed 4013. Both fits reached their minimum at step 256 of 384. We selected by the mean development WER over language and condition. The clean fit yielded 108 word errors across those views, the original model 109 and the noise fit 110. We exclude an interrupted experiment on a temporal residual at the acoustic projection.

### 7.2  Test design

We sum substitutions, deletions and insertions and divide by reference words. We keep accents and digits. Primary acoustic comparisons use known language and unedited output. FLEURS uses paired sentence IDs, audiobooks use readers and EdAcc uses conversations. Without trustworthy speaker IDs for the Portuguese conversational shard, we resample contiguous groups of 50 clips as a sensitivity check.

<!-- page -->

## 8. Recognition results

| Recording set | Clips | Base WER | Selected WER | Change, pp | 95% interval |
|---|---:|---:|---:|---:|---:|
| FLEURS PT | 919 | 2.897 | 2.934 | +0.037 | [−0.027, +0.113] |
| FLEURS EN | 647 | 3.644 | 3.679 | +0.034 | [−0.063, +0.141] |
| FLEURS PT, 12 dB | 919 | 3.162 | 3.107 | −0.056 | [−0.294, +0.091] |
| FLEURS EN, 12 dB | 647 | 3.967 | 4.008 | +0.041 | [−0.063, +0.148] |
| MLS Portuguese | 871 | 3.375 | 3.378 | +0.003 | [−0.040, +0.062] |
| LibriSpeech other | 2,939 | 2.944 | 2.914 | −0.030 | [−0.066, +0.002] |
| NURC-SP shard 0 | 3,654 | 12.324 | 12.391 | +0.068 | [−0.016, +0.148] |
| EdAcc shard 5 | 1,641 | 15.314 | 15.320 | +0.007 | [−0.111, +0.084] |

**Table 6.** WER in percent, with paired differences in percentage points. Lower is better. The first six rows use BF16, the last two use MLX. The noisy FLEURS rows reuse the original recordings. These are local evaluations of specific splits [13, 14, 16–18].

![Paired word error changes in clean speech and conversation](figures/speech.svg)

**Figure 2.** Every 95% interval includes zero. This does not establish equivalence. The 16 fewer English audiobook errors came from 53,021 reference words. Portuguese MLS gained one error over 31,796 words.

The primary target was a reduction of at least 0.05 points in mean noisy WER, with at most 0.05 points of degradation per clean language. The baseline mean was 3.5646%. The noisy fit reached 3.5798%, and the clean control 3.5572%. Neither passed.

In EdAcc the noise-trained model reached 16.023%, adding 205 errors. A single recording accounted for 122 of them. The remaining difference was still +0.287 points. We can identify excessive insertions from counts but cannot infer what the model repeated. Only seven conversations are present. A [sensitivity analysis](https://github.com/davi-1337/nexo-model/tree/main/lab/fonlume4/speech_analysis) enumerates all ordered bootstrap samples of these seven groups.

<!-- page -->

## 9. Use, limits and reproducibility

### 9.1  Local inference

The Apple Silicon implementation uses a six-bit speech base and a four-bit editor. We add dense offsets at runtime. Following work on source-based speculative decoding [19], we find a matching suffix in the transcript and draft up to 16 tokens. We prefer the nearest match by position. The target model verifies every proposed token, rewinds rejected cache entries and alone decides what to emit. Batch shape and quantization can change numerical decisions. We do not assume identical strings across devices.

A development example illustrates the effect of changing the training mix. The desired second line is spoken as a formatting command. The first masked fit kept the words of the command. The expanded fit removed them and made the break.

> **Input**  Teste de elenco. Nova linha. Amanhã às nove no estúdio.<br>
> **Before**  Teste de elenco. [break] Nova linha. [break] Amanhã às nove no estúdio.<br>
> **After**  Teste de elenco. [break] Amanhã às nove no estúdio.

An example about baskets exposed a remaining problem. The source used the imperative “Leva”. The draft changed it to “Levou”, a past-tense verb. The verifier returned the original for review. Returning the source avoids that change but leaves the retracted quantity in place. The check cannot certify grammatical tense, intent or factual accuracy.

### 9.2  Experimental boundaries

The design changed after development results. The lexical verifier was motivated by test errors. The synthetic groups do not represent independent speakers, and the comparison spans different prompts and quantization settings. We report paired uncertainty for the evaluation sample, without adjustment for multiple comparisons. The data do not establish superiority over other products or a global ranking. A fresh bilingual evaluation with recorded corrections, accents, semantic judgments and separate latency measurements remains necessary.

### 9.3  Computing and release

Three short rentals of eight A100 SXM4 40 GB devices on Vast reported charges of USD 5.572, 3.547 and 0.872. The total of USD 9.991 includes transfers, setup, evaluations, interruptions and repeated work. It excludes local compute, the cost of pretraining and the cost of creating prior releases. During two interruptions the first expanded checkpoint and one pass-specific checkpoint failed to transfer. We retained both development reports. The repeated expanded run selected the same step with different hashes. We publish only verified files.

The [results archive](https://github.com/davi-1337/nexo-model/tree/main/research/fonlume4/results) includes training histories, selected hashes, scorer versions and paired aggregates. The [laboratory](https://github.com/davi-1337/nexo-model/tree/main/lab/fonlume4) documents data provenance, exact commands and protocol changes. No individual evaluation audio, references from restricted corpora or private dictation is included in the report.

<!-- page -->

## References

[1] Q. Wang et al. [From Transcription to Reformulation](https://arxiv.org/abs/2610.41292). Grounded generative speech recognition, October 2026.

[2] S. Liu et al. [Select or Rewrite](https://arxiv.org/abs/2610.15056). Generative ASR post-editing from multiple hypotheses, October 2026.

[3] Nanbeige Team. [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12). Model, tokenizer and implementation, 2026.

[4] Z. Zhu et al. [Loop Dropout](https://arxiv.org/abs/2609.34218). Regularizing shared updates in looped language models, September 2026.

[5] C. Ekbote et al. [How to Loop Your Transformer](https://arxiv.org/abs/2610.40325). Scaling, specialization and parallel inference, October 2026.

[6] E. J. Hu et al. [LoRA](https://arxiv.org/abs/2106.09685). Low-rank adaptation of large language models, ICLR 2022.

[7] A. Barali. [Dictation Cleanup Dataset](https://github.com/AbhishekBarali/dictation-cleanup-dataset/tree/a587a62960bc40b24c717c2524d03062c9208ffa). Public train split, held-out prompts, scorer and model predictions, 2026.

[8] A. Sorokin. [Improved Grammatical Error Correction by Ranking Elementary Edits](https://aclanthology.org/2022.emnlp-main.785/). EMNLP 2022.

[9] A. N. Angelopoulos and S. Bates. [A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](https://arxiv.org/abs/2107.07511). 2021.

[10] J. Baik et al. [DASH](https://arxiv.org/abs/2606.19203). Dual-view self-distillation for robust speech recognition, Interspeech 2026.

[11] S. Cheung, V. Lam and X. Wu. [When Does Fine-Tuning Hurt?](https://arxiv.org/abs/2611.41510) Cross-domain generalization in Cantonese ASR, November 2026.

[12] J. Mack et al. [Cohere Transcribe 2](https://cohere.com/research/papers/cohere-transcribe-2-0-robust-speech-recognition-with-timestamps-2026-12-07). [Pinned model](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/e317dfd3fbb332e2478a9d8f6672a5a73731ce6b), December 2026.

[13] V. Pratap et al. [MLS, A Large-Scale Multilingual Dataset for Speech Research](https://www.openslr.org/94/). Interspeech 2020.

[14] A. Conneau et al. [FLEURS](https://arxiv.org/abs/2205.12446). Few-shot learning evaluation of universal representations of speech, 2022.

[15] J. Carletta et al. [The AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/). English meeting scenarios and headset recordings.

[16] V. Panayotov et al. [LibriSpeech](https://www.openslr.org/12/). An ASR corpus based on public domain audio books, ICASSP 2015.

[17] S. E. Leal et al. [Tarsila-ASR](https://www.isca-archive.org/interspeech_2026/leal26_interspeech.html). Brazilian Portuguese recognition and the NURC-SP material, Interspeech 2026.

[18] R. Sanabria et al. [The Edinburgh International Accents of English Corpus](https://arxiv.org/abs/2303.18110). 2023.

[19] R. Staruch and F. Graliński. [Prompt-Based Speculative Decoding for Grammatical Error Correction](https://arxiv.org/abs/2612.01605). December 2026.
