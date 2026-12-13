# Can a reward improve a fast dictation editor?

## Protocol before fitting

DizFIO E is an English text experiment. It chooses between copying the message and applying one of several bounded edits. There is no live exploration. The policy never acts on user text or learns from user feedback.

I used the licensed [C split](cleanup.md) and reserved the same 623 validation messages. I already knew the earlier aggregate results on the public test. This is a follow-up. Neither test inputs nor their labels enter proposal design, reward fitting or threshold selection. Only the training file supplies examples during development. Before opening the external evaluation I freeze the source and learned coefficients. The final 374 rows use the [pinned upstream scorer](../external/README.md). No post-test tuning.

The controls are copy, the previous C gate, the first proposal from E, matched supervised imitation, and policy optimization on the same actions, features and messages. I also remove the extra cost for changing clean text to measure its effect. Use seeds 17, 42 and 73. Average each policy's coefficients once, before inference. Report individual runs too. Keep the copy logit fixed at zero, breaking ties in its favor. The main outcome is correctly edited messages alongside retention of clean inputs and content damage. I would only prefer the reward-trained policy to imitation if it fixes more required edits without losing clean retention or increasing damage. I also measure median and 95th percentile CPU time with the fitted model already loaded.

## Result

**The reward did not beat imitation.** On the 374 public messages it preserved one more clean input but corrected two fewer messages. I would keep the supervised control for research and ship neither. The public [D adapter](d.md) is unchanged.

| Policy | Clean retained /184 | Correct edits /190 | Damage flags /374 |
|---|---:|---:|---:|
| Copy | 184 | 0 | 0 |
| C | 179 | 12 | 4 |
| E, first available edit | 138 | 36 | 65 |
| E, supervised imitation | 178 | 19 | 8 |
| E, reward with weaker clean penalty | 173 | 23 | 14 |
| E, full reward | 179 | 17 | 7 |

Comparing reward with imitation across 10,000 paired resamples of upstream personas, the change in correct edits was −1.05 percentage points (95% interval −3.55 to +1.58). Retention changed by +0.54 points (0 to +1.88) and damage by −0.27 points (−0.95 to 0). The change from C to the full reward policy included new edit proposals. That comparison cannot isolate the effect of reinforcement learning.

Each full reward run scored 179/17/7 in table order. Each weaker-penalty run scored 173/23/14. Imitation scored 179/17/6, 179/17/7 and 178/19/8 for seeds 17, 42 and 73 respectively. Averaging weights can change a decision even when most individual seeds agree. The grader flags a kind of content loss. It does not detect every change in meaning.

I tried these new phrases after freezing the experiment. Both policies handled the correction in the first message. The reward policy missed the duplicate in the second.

| Input | Imitation | Full reward |
|---|---|---|
| Ship on Friday. Sorry, Monday. | Ship on Monday. | Ship on Monday. |
| The the truck is ready. | The truck is ready. | The the truck is ready. |
| We tried very very hard. | We tried very very hard. | We tried very very hard. |
| I need seven, sorry, eight lamps. | I need seven, sorry, eight lamps. | I need seven, sorry, eight lamps. |

The last input exposes a hard limit. The [candidate generator](../edit_actions.py) can propose a change for digits or weekdays. It has no equivalent action for those spoken numbers. No adjustment to the reward can select a missing action.

## How the policy learns

I used a **one-step contextual bandit with full feedback**. Every input has a finite menu of actions, so I can calculate the reward for every possible choice against a training reference. [Edit-Aware Reward Modeling, ACL 2026](https://aclanthology.org/2026.acl-long.1900/) motivated giving partial corrections some credit. Its Chinese grammar task is different from English dictation. [Work on KL-regularized contextual bandits, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/9b04b2d8c488ed1e943401dcdd927216-Abstract-Conference.html) motivated checking whether the reference policy covers useful actions.

1. I derived edit candidates and numerical rewards from the [Dictation Cleanup Dataset](https://github.com/AbhishekBarali/dictation-cleanup-dataset/tree/a587a62960bc40b24c717c2524d03062c9208ffa), copyright 2026 Abhishek Barali, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Of 2,714 training inputs, 626 had at least one alternative to copying. Those inputs yielded 1,438 choices including copy. The remaining inputs have zero policy gradient. Inputs above 4,096 characters always pass through.
2. I scored choices with 114 coefficients over edit type, punctuation, context and span properties. The policy receives no labels, ID, persona or expected answer at inference. The supervised target is the exact edit when available, otherwise copy.
3. I froze the imitation probabilities and optimized a separate copy of the weights to maximize expected reward minus 0.25 times the KL divergence from that reference. I summed over every action for each training input. A masked softmax excludes padded choices. Copy earns zero, exact repair earns two and changing a clean message costs four (one in the weaker control). For other edits, I took the relative reduction in Levenshtein distance, floored it at −1, then subtracted 0.35. That automated signal can reward a semantically wrong answer.
4. Both stages used Adam at 0.03, 30 epochs and minibatches of 64. Imitation included an L2 gradient term of 0.001 times the weights. Only the small policy changes. At inference I take the highest score deterministically. No sampling, reward calculation or neural text generation runs in the editor.

I did not use [DPO](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html). These training pairs give a target rendering. They lack independent preference judgments between candidate answers, including fluent alternatives that may change intent. The [tests](../test_policy.py) check the policy gradient against finite differences, reverse the reward direction, verify the frozen anchor and check tie handling. This is an offline experiment without live exploration or human feedback.

## Development and CPU cost

On 623 validation inputs, C kept 249 of 252 clean messages and corrected 26 of 371 others. Imitation kept 247 and corrected 32, full reward kept 249 and corrected 33 and weaker protection kept 245 and corrected 45. Development made the reward look more promising than the external results did.

An initial 107-coefficient policy spent most of its time searching arbitrary text spans for repeated blocks. I changed to a token index, bounded the search to 36 tokens and added contextual cues for repeats and fragments. The new policy fixed one additional validation message. Both versions retained 249 clean messages. I made those changes before freezing the public evaluation.

| Editor | Median ms | 95th percentile ms | 99th percentile ms |
|---|---:|---:|---:|
| C | 0.0497 | 1.5027 | 2.4564 |
| E prototype | 0.0619 | 3.2636 | 5.1801 |
| E frozen | 0.0289 | 0.7220 | 1.0604 |

I timed 3,115 calls per editor after warm-up on an M4 Pro, 24 GiB, macOS 26.7 and Python 3.12. I shuffled the 623 validation messages five times with seed 42. Each call includes proposal generation and ranking. C ran first. Timings exclude process startup, model loading, ASR, UI and insertion. The search change accounts for a different implementation path, so speed cannot be credited to the reward itself. A repeat from a clean source archive reproduced the predictions' aggregate scores and measured 0.683 ms at p95 for E.

## Reproduce

Start with the [C training steps](cleanup.md#reproduce) and the [external text setup](../external/README.md#reproduce-on-apple-silicon). The external evaluator verifies the published scorer files before loading them. The [frozen source](https://github.com/davi-1337/nexo-model/tree/b541affbb9b42f210139fb3db3d3e92d52a84b00) checks exact file and coefficient hashes. Run from the source root.

```sh
uv run --locked --offline python -m unittest test_policy
uv run --locked --offline python policy.py train
uv run --locked --offline python policy.py latency --frozen e15962301711c02794d04f236b7695339fe58723b7e3fecf2b25b70b16147369
uv run --locked --offline python policy_eval.py
uv run --locked --offline python - <<'PY'
from policy import load, predict
from policy_eval import FROZEN
print(predict("Ship on Friday. Sorry, Monday.", load(FROZEN)["reward"]))
PY
```

All fitted coefficients remain in the ignored `.local/e` folder. The scorer rejects a different fit. Use a separate checkout for further experiments.
