# Can a reward improve a fast dictation editor?

## Protocol before fitting

DizFIO E is an English text experiment. It chooses between copying the message and applying one of several bounded edits. There is no live exploration. The policy never acts on user text or learns from user feedback.

I used the licensed [C split](cleanup.md) and reserved the same 623 validation messages. I already knew the earlier aggregate results on the public test. This is a follow-up. Neither test inputs nor their labels enter proposal design, reward fitting or threshold selection. Only the training file supplies examples during development. Before opening the external evaluation I freeze the source and learned coefficients. The final 374 rows use the [pinned upstream scorer](../external/README.md). No post-test tuning.

The controls are copy, the previous C gate, the first proposal from E, matched supervised imitation, and policy optimization on the same actions, features and messages. I also remove the extra cost for changing clean text to measure its effect. Use seeds 17, 42 and 73. Average each policy's coefficients once, before inference. Report individual runs too. Keep the copy logit fixed at zero, breaking ties in its favor. The main outcome is correctly edited messages alongside retention of clean inputs and content damage. I would only prefer the reward-trained policy to imitation if it fixes more required edits without losing clean retention or increasing damage. I also measure median and 95th percentile CPU time with the fitted model already loaded.
