# Fonlume 2 experiment registry

13 December 2026. Decisions recorded before fitting. See [protocol](evaluation-protocol.md) and the separate speech entry. The previous [D experiment](../docs/d.md) scored 38 exact edits but altered 48 of 184 clean messages on Dictation Cleanup. The [E policy](../docs/policy.md) had only 17 exact edits with seven damage flags. These known public scores make this suite a regression test. Do not select checkpoints on it.

## E0 · feasibility and ceiling

Does bounded candidate generation cover at least 10% of changed development messages? Compare copy, the previous E proposal set and the extended bilingual proposals. Count exact targets anywhere in each set, unconditional first proposal damage and bypass rate. A missing target cannot be recovered by ranking. If coverage falls below 10%, expand on train examples before fitting. No fitting on dev. CPU pilot, no rental. Stop on duplicate IDs, non-finite scores or hash drift.

## E1 · supervised evidence

Can a frozen multilingual encoder identify an actual correction more reliably than lexical cues? Hold proposal sets, optimization, folds and seed 214 fixed. Score copy at zero. Compare an MLP on hashed lexical features alone to the same MLP with pooled contextual states around the changed span. Start with strict training and report the expanded English arm separately. Train on the train split only, plus the named auxiliary pool in the expanded condition. Use the combined development sets. Test untouched until the selection record is saved. Tiny-batch overfit, permuted labels and optimizer-resume equivalence precede the full fit. Budget 30 epochs at most per branch, one local CPU job, zero rental. Stop on collapse or non-finite loss.

Primary utility in counts is exact repairs minus four times changes to clean inputs minus incorrect changes to dirty inputs. Select on dev across thresholds 0.50, 0.70, 0.85 and 0.95. Prefer fewer changed clean inputs on ties. Require at least three utility points above copy for a useful prototype. Credit contextual states only for a gain of three over the lexical ablation with no extra clean changes. Also report oracle coverage, per-language exact and clean counts, character error, risk proxies and CPU times. A useful experiment can still fail deployment.

## E2 · reward

Can exact expected reward with a frozen KL anchor improve the best supervised architecture? Use the same examples and proposals. Compare continuing supervised updates against the same number of expected-reward updates from a common supervised checkpoint, including the copy action. Require three additional development utility points and no extra clean changes over continued supervision. Stop after ten continuation epochs per branch. Reward is an automated proxy. Check the independent upstream scorer only after freezing. Do not substitute a winning proxy for a human evaluation. Cap rental at zero for these three probes.

## Release decision

Any critical unapproved mutation, missing app timing or absent speaker study blocks automatic insertion. A research checkpoint may be distributed with the exact dependency, scope and negative evidence if rights and reload checks pass. Retain the current app and the prior checkpoints for rollback. Record failures and any protocol deviations alongside the run.

### Pre-fit refinement

Before fitting on the new corpus, an early protected grammar on the historical development split had 56 reachable edits out of 371 versus E's 66. Restricting numbers and quotations costs coverage. Inspection of training rows suggested treating a comma-delimited hesitation and a repeated opening clause as units. Add those proposals and include the single-token wait cue. Keep the hard constraint against changing numbers. E0 reruns on combined development. Require identical token caps for all branches, including lexical inference.

Final limits before fitting are 510 UTF-8 bytes and 512 tokens including boundaries, twelve total choices and no number substitutions. Preserve longer inputs. Use three gates in sequence. For each architecture choose reward only on the stated margin. For each data arm choose contextual only on that same margin. Switch from strict to expanded only on the same margin. Preserve the best qualifying contextual arm separately for comparison and reload both from disk.

### E3 · adversarial regression and deterministic constraints

The independent internal probe found two faulty outputs from E1 on new invented prompts. A Portuguese count lost its first item and an English request to wait lost the verb. Before any test scoring, repeat E1/E2 with a guard on ambiguous “um”, English literal wait, emphasis and verbatim cues. Keep temperatures, thresholds, split hashes, seed and utility fixed. Success requires both failures to be corrected, no increase in dev changes to clean inputs and at most two fewer exact repairs. Preserve the original score. Those two authored probes are regression checks only.

### G1 · rewrite candidate

The initial development set had 53 reachable corrections out of 213. To measure that ceiling without the proposed edits, fit [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) with reasoning disabled and a fresh adapter, using only the strict multilingual set, one pass, target-only loss. Compare the unadapted base under the same prompt with the lowest development loss checkpoint at halfway or the end. Same inputs and greedy generation, maximum 96 tokens for short prompts. Require at least five extra exact repairs overall and no loss of copy accuracy per language. Reject on empty generations or any critical meaning reversal, irrespective of utility. Keep separate from automatic insertion. Use the local M4 Pro, one Metal job, pilot before scaling, stop at nonfinite loss or over 10 GB MLX allocation. No rental. Continue with a bounded editor if unrestricted rewriting is unsafe.

### E4 · separate proposals at fit and inference

E3 changed the selected branch. Its 15 exact matches lost three against E1 and missed the predeclared bound. An exploratory development probe applying the new guard only at inference retained 18 matches and reduced wrong edits to three. Reproduce E1 with the original candidate space in optimization, then apply the extra veto at inference. Keep E1 hyperparameters, rerun with seeds 214, 215 and 216 to check stability. Fix seed 214 as the evaluated checkpoint regardless of rerun outcome. Compare against the frozen contextual arm, copy, ungated candidates and the earlier systems. Use the same stricter veto for all new guarded predictions. Do not tune after test evaluation.

### S3 CUDA and N1 · two A100 trials

Retrospective record of the GPU stage. The two Linux scripts and pinned data were fixed before launch. S3 CUDA used 256 clips, 64 updates, final checkpoint and 25% playback strength. Evaluate 100% on development only. N1 used one pass over 999 strict pairs and the minimum development target loss from eight checkpoints. The runs finished before this entry was written. Neither is an independent replication of a local training run.

Before N1 generation, compare the same mixed 4/6/8-bit MLX base with and without the selected adapter. Compare a smaller variant using four bits in the output projection, re-quantized from eight bits. Keep the smaller variant as a download recipe only if dev copy and repair counts each match or exceed the uncompressed head and CER rises by at most 0.005 absolute. Report all three on the same 108 test items already used for G1, greedy, 96 generated tokens, trimmed output. Report serial latency including prompt and full decoding for the first 24 test prompts after one warm-up. Batch timings are throughput measures. Report numeric and polarity flags even for losing models. The test set is shared diagnostic evidence. New independent speakers and app-level validation are still needed.

### N2 · extend exposure after N1

N1 dev loss fell at every checkpoint. On the MLX base only 7/48 dev edits were exact, against 3 without training. Try a fresh seed-214 fit, three independently shuffled passes of the original 999 examples, batches of eight and LR 0.0002. Leave initialization, LoRA placement, target masking, checksums, clipping and all input families identical. Select by minimum target loss on 108 dev items. Prefer the N2 package to N1 for research if it adds five or more dev edits without losing copy matches or increasing numerical/polarity flags. No automatic deployment. Measure compact and tuned N2 under the earlier compression rule. This combines LR, update count and order changes. The test is reused across experiments. The decoder speed probe alternates serial and 16-token prompt lookahead order at fixed weights per example and uses complete generation to EOS with a fallback at the cap. It reports any byte disagreement. The first mixed-precision editor failed the copy comparison, so there is no reason to deploy it for latency alone.
