# Can a reward make a selective editor safer?

13 December 2026. In twelve matched development comparisons, reward training lost nine and tied three against continued supervision. Those runs changed how the model **chose among the same edits**. A separate experiment below measures how often the right edit was available in the first place.

## A counterexample that runs offline

Run this diagnostic after the project dependencies are installed. It reads only synthetic fixtures in the script, the proposal code and the training reward. It loads no checkpoint.

```sh
uv run --locked --offline python -B research/lit-reward.py
uv run --locked --offline python -B research/lit-reward.py --initial
```

The [script](lit-reward.py) first asks whether an exact target is reachable. It enumerates [existing proposals](../v2edit/actions.py), including copy, then applies the same generator a second time to every distinct result. The second pass is an experimental search over strings. It has no learned selector and no permission to insert text.

On [nine intentionally chosen repair cases](lit-reward.json) with the E3 ambiguity veto, one call could produce **1/9** targets, two calls **7/9**. Total distinct choices counted per case rose from 29 to 43. The [initial variant](lit-reward-initial.json) without that veto reached **2/9** and **8/9** with 30 and 44 choices. Ten first-pass non-copy choices received the same zero reward as copying. These examples were constructed to expose composition failures. The identity controls informed the E3 veto, so this is a development diagnostic. The numbers describe reachability on these inputs only.

| Synthetic source | One call | Two calls |
|---|---|---|
| Hum, fale com a Lara, quer dizer, Sara. | Can remove the hesitation or correct the name. | Can produce “Fale com a Sara.” |
| Plan A goes to Leo, I mean Mia. Plan B goes to Mia, I mean Leo. | Either replacement leaves the other repair unresolved. | Both owners can be corrected. |
| Uh, update git hub, I mean git lab. | Misses the target. | Still misses “Update GitLab.” |

Larger proposal sets also create bad options. In the initial run, “Um, dois, três.” admitted “Dois, três.” and “Please wait, I mean it.” admitted “I mean it.” E3 removed both proposals. It also blocked a legitimate change from “O total é um, digo, dois.” to “O total é dois.” Both variants proposed changing the verb “react” to the framework name in an English control. These are possible strings before ranking. A learned gate may reject them. Probe the original and enlarged sets on a fresh grouped sample before using either in a fitted system. A two-step expansion with at most 12 options per call considers at most 144 second-level paths per message before deduplication. A length floor applied at each step can allow cumulative loss. Revalidate against the original source.

A second test supplies adversarial drafts directly to the reward, independently of the generator. Swapping an owner with an approver, changing one letter of a name or appending an unsupported deadline each earned 0.0, tying copy. The approved draft scored 2.0, empty output −4.0 and a one-word answer about −3.91. A changed digit and added negation both triggered the narrow risk flag. The swapped-role draft did not. The harmful alternatives in this test were **outside** the current proposal set. This exposes a weakness in the reward if the action space grows. It does not show that the trained system produced those outputs.

## What the current experiment optimizes

The [registered E0 to E2 experiments](experiment-registry.md) use a full-information, one-step contextual bandit. For input $x$, let $A(x)$ include copy and all allowed proposals. Each proposal $a$ yields a string $d_a$. The supervised label is the index of an exact training target $y$ when available and copy otherwise. Unreachable targets therefore teach conservative behavior. Count such cases by language. They cannot be repaired by changing the objective alone.

[Current reward code](../v2edit/metrics.py) tests conditions in this order.

1. Copy earns 0.
2. A changed draft that is empty after trimming, or changes an already clean input, earns −4.
3. An exact changed target earns 2.
4. Other changes receive $\operatorname{clip}_{[-4,0]}(0.5 - D(d_a,y)/\max(1,D(x,y)) - 2c)$. Here $D$ counts character edits and $c$ is one when either the number sequence or the protected marker sequence matches neither source nor target.

Thus an inexact change cannot earn positive reward. Any nonempty new exact target still relies on the quality of its label. A copious supply of identity rows can make abstention attractive. The registered selection utility counts fixes minus four times clean changes minus incorrect changes on dirty inputs. It differs from the smooth training score and shares its reference text, so it is only partially independent.

The [training objective](../v2edit/train.py) minimizes the following mean over active inputs. The reference $q$ is the supervised checkpoint evaluated once without gradients. The same valid-action mask is required in both distributions.

$$
L(\theta)=\frac1n\sum_i\sum_{a\in A(x_i)}p_\theta(a\mid x_i)
\left[0.25\left(\log p_\theta(a\mid x_i)-\log q(a\mid x_i)\right)-r_i(a)\right].
$$

For a fixed finite action list this sum is exact up to floating point. No sampled text rollouts or learned critic are needed. Copy-only examples have zero policy gradient. With reward ties, the KL term pulls the policy back toward the reference. This objective does not train a policy to decide how long to listen. Such a sequential objective would require actual prefix trajectories, counterfactual costs for waiting and a separate latency study.

Compare the same head, features, action mask, training rows, optimizer state, batch order and ten continuation epochs with continued cross-entropy. Record active rows, update count, examples, elapsed seconds and peak memory for both. Equal updates can cost different amounts. If wall times diverge materially, add a second time-matched comparison. The preregistered rule requires at least three additional development utility points with no more clean changes. Report language regressions even if aggregate utility improves. Measure the final exported deterministic behavior separately from expected reward.

## Matched local continuation

The [seed 214](results/edit-214.json), [seed 215](results/edit-215.json) and [seed 216](results/edit-216.json) reports preserve the complete development grids. The [reader](lit-measure.py) selects the maximum registered utility per branch, breaking ties by kept clean inputs and then higher threshold. Each cell shows **continued SFT / expected reward** on the same 431 development inputs, including 218 identities and 213 required edits. These are E4 training runs with the ambiguity veto disabled during fitting.

| Training data | Features | Seed 214 | Seed 215 | Seed 216 |
|---|---|---|---|---|
| strict | lexical | 6 / 3 | 5 / 3 | 6 / 3 |
| strict | context | 4 / 4 | 4 / 4 | 5 / 5 |
| expanded | lexical | 14 / 9 | 16 / 9 | 14 / 9 |
| expanded | context | 16 / 13 | 15 / 13 | 15 / 13 |

Expected reward tied in three of twelve comparisons and lost in nine. The same development messages and repeated seeds make these dependent comparisons. None clears the +3 utility margin. For instance, in the expanded lexical arm with seed 214, reward training raised exact fixes from 18 to 29 while raising wrong edits from four to 16 and losing one clean input. Utility fell from 14 to 9. In the strict contextual arm, equal utility concealed six additional fixes and six additional wrong edits. Neither accuracy alone nor a falling training objective settles the decision.

For each architecture and data arm, the [training loop](../v2edit/train.py) loads the same 20-epoch head and optimizer state, then continues ten epochs under each objective. The reports include total run time across branches, not separately measured objective-level compute or joules. This controls training examples and updates. It does not demonstrate equal wall-clock cost. The primary seed stayed fixed at 214. No online RL, policy deployment or separately judged human preferences are implied.

To regenerate the table, run `python3 research/lit-measure.py` from the model repository.

## What the evidence supports

* **Local negative result.** The [historical E policy](../docs/policy.md) corrected 17/190 public English edits and preserved 179/184 clean messages. Imitation corrected 19 and preserved 178. The paired difference in edit accuracy was −1.05 percentage points with a 95% persona interval from −3.55 to +1.58. A weaker clean penalty raised fixes to 23 and damage flags to 14, versus seven under the stronger penalty. This motivated a continuation control and a proposal audit.
* **Direct ASR evidence.** [Dutta et al., Tables 6 to 8](https://arxiv.org/pdf/2612.15931), a December preprint, report mean WER across nine English development sets of 8.43% at a common checkpoint, 9.39% after continued SFT and 8.08% after GRPO. On LibriSpeech dev-clean alone, continued SFT wins 1.45% to 1.77%. Their separate ablation uses eight H100s. Main training uses 64, with 6,000 human-labeled hours for RL. Single runs, English only. No verified reproducible Nexo-scale checkpoint follows from this comparison.
* **Synthetic speech can change the answer.** [Kumar et al., Table I](https://arxiv.org/pdf/2607.08409v2) connected WavLM Large to Llama 3.2 1B with a projector and rank-16 LoRA. On an H100, with 54 hours of synthetic banking audio and 6.55 hours of real English test calls, SFT scored 36.71% WER and direct GRPO 22.09%. Insertions dropped from 24.79 to 8.39 while deletions rose from 2.55 to 5.15. Using real training calls reversed the direct comparison, 10.27% versus 10.78%. SFT then GRPO reached 9.49% on real training data. The source calls and adaptation rights are separate dependencies. A copy of this experiment would require matched compute and consent.
* **Independent acoustic support.** [Xiong et al.](https://arxiv.org/pdf/2609.14455) train Qwen2-Audio-7B with eight candidates and a frozen 0.3B CTC judge. On distant-microphone AMI, adding acoustic support reduced WER from 35.89% to 34.71% relative to schedule-matched WER-GRPO, with 22.3% fewer insertions. Five other tiers lacked a detectable WER difference. A judge trained for English may penalize accented or mixed words. Test calibration and deletion before using its signal. Apply it to the verbatim branch because removing a disfluency changes the acoustic alignment.
* **Language switching.** [Nguyen et al., Interspeech 2026](https://www.isca-archive.org/interspeech_2026/nguyen26_interspeech.html) report up to 89.6% relative mixed error reduction in-domain and 20% out of domain from 100,000 English-Mandarin DPO pairs. The experiment targets translation, omission and hallucination in audio models. Test those three errors individually in PT-BR/English rather than transferring the percentages.
* **Editing.** [Li et al.](https://aclanthology.org/2026.acl-long.1900/) find useful edit-aware rewards in Chinese grammar correction. Report single-output results separately from selecting the best of 16 attempts. [Gao et al.](https://arxiv.org/abs/2210.10760) show why continued improvement on a learned proxy can coincide with degradation on an independent reward.

## A richer reward to test after annotation

This is a proposed extension. It is **unimplemented** in E2. It requires training-only fact annotations and an evaluator that does not share the proposal rules. Use independent reviewers to mark ambiguity, acceptable renderings, protected facts and the language of technical spans. Keep the scorer for final evaluation outside this loop.

1. Score silence separately. Require empty output for adjudicated non-speech. On voiced input, reject an empty response, an invented claim, an omitted required fact, an unsupported addition, a change in owner, number, unit, date, polarity, modality or condition, or an altered literal identifier. Mark unresolved cases for review. The proposed training penalty is −4 per failed example with no stylistic credit. Count all failure types separately.
2. For an identity example, give exact preservation +1 and any unnecessary alteration −2 unless a critical failure already applies. Include near-identical repairs with only a changed cue, so unconditional copying loses achievable points.
3. For eligible corrections, award up to one point for resolved links, 0.4 for removing only annotated filler spans, 0.3 for required punctuation and formatting, and 0.3 for naturalness from a blind independent preference label. Deduct up to one point for unwarranted changes outside authorized spans. Divide each earned component by its applicable count. Missing labels earn zero and must be reported as missing. Hold the label mix fixed across arms. Freeze these provisional weights before running the extension and test a half/double clean penalty.
4. For partial drafts, compare only with claims available at that prefix. Score unnecessary churn separately. Identical prefixes with incompatible endings must generate identical drafts up to the boundary under fixed decoding. No reward may use a future deadline to edit the current draft.

Before training, attempt always-copy, always-edit, empty, one-token, repetitive, plausible extrapolation, translated mixed text, swapped parties, dropped conditions, altered quantities, unsupported dates and unnecessary refusal. Include ties, mismatched number formats, legitimate paraphrases and deliberate emphasis. Use a separately authored challenge set and record false approvals as well as false rejection. Count Review as an outcome with time and coverage cost. Compare each objective at fixed coverage and across its complete risk versus coverage curve.

## When to spend more computation

| Alternative | Justification and decisive control |
|---|---|
| [DPO](https://arxiv.org/abs/2305.18290) | Use verified preferred/rejected pairs with the same input, a frozen reference and a matched supervised run on chosen outputs. Identity initialization should yield log 2. Reverse pairs and verify the gradient reverses. Without independently checked pairs, stay with the existing controls. |
| [ORPO](https://arxiv.org/abs/2403.07691) | Compare against DPO if the reference pass limits memory. Measure actual memory savings and clean retention. Both still depend on valid pair labels. |
| [GRPO](https://arxiv.org/abs/2402.03300) and verifiable rewards | Consider only if generation creates useful alternatives outside the finite list. Start with four samples per prompt, fixed temperature and frozen reference. Record distinct strings, all-tie groups, generated tokens, reward by length and per-language cost. If virtually all groups tie, inspect data and proposal diversity before increasing samples. |
| [Dr. GRPO](https://arxiv.org/abs/2503.20783), [DAPO](https://arxiv.org/abs/2503.14476), [length control](https://arxiv.org/abs/2602.05261) | Diagnostics for difficulty weighting, clipping and length drift. Their reasoning results establish no gain for short dictation. Ablate one normalization choice at a time, checking whether a shorter answer lost a clause. |
| [PPO-style human preferences](https://arxiv.org/abs/2203.02155) | Requires a separately validated reward model and human preferences. High cost relative to exact enumeration in this task. Reserve for open-ended prose with reliable bilingual supervision. |

For a sampled method, report both a fixed-data comparison and a fixed-compute comparison to continued SFT. Charge every rollout, reference pass, verifier and failed sample to its arm. Precommit the elapsed or accelerator budget after timing a small batch. Use paired group intervals, repeat close cases with at least three seeds and keep all failed checkpoints out of automatic insertion. No online learning from ordinary dictation.
