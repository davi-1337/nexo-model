# A second pass over dictated text

## Question and timing

This is an extension to the [evaluation plan](protocol.md). We added it after fitting the shared dense and rank-eight editors and inspecting their development curves, before looking at external predictions for any new editor. In the shared dense run, the second epoch had a lower development objective than the third (0.23468 versus 0.24961). Its most accurate classifier arrived one epoch later. A training loss and a routing decision need separate evaluation.

## Rationale

The [Nanbeige4.3-3B checkpoint](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12) applies 22 physical blocks twice, with a distinct attention cache at each depth. In the first experiment, both passes use the same update, while the backward pass stops at the entrance of the last twelve blocks of the second pass. This can couple a first-pass forward effect to a learning signal generated only in the second pass.

[Zhu et al.](https://arxiv.org/abs/2609.34218) found a late-loop bias in low-rank adaptation and proposed masking entire update applications with inverse-survival rescaling. [Ekbote et al.](https://arxiv.org/abs/2610.40325) studied loop-specific specialization in pretraining. The [survey by Le et al.](https://arxiv.org/abs/2611.35712) emphasizes that useful depth depends on the compute budget and the measured task. Their results motivate the following comparisons. They cannot predict whether two passes help Portuguese and English dictation.

## Additional fits

All four use the same data, schedule, seed, dense learning rate, edit-token weights, decision loss, and 0.5, 1, 2 and 3 epoch development checks as the original dense editor. The base weights are frozen. For the last twelve blocks, train every K and V offset entry independently. Run each scheduled pass of the backbone. Do not add layers or test-time passes.

| Method | First pass | Second pass | Gradients |
|---|---|---|---|
| `dense` (first experiment) | shared offset | shared offset | truncated |
| `late` | frozen | dense offset | second pass only |
| `tied` | shared offset | shared offset | both passes |
| `drop` | masked shared offset | masked shared offset | both passes |
| `split` | first offset | second offset | both passes |

In `drop` a Bernoulli mask with survival 0.85 is independent by example and pass and shared across all updated layers and projections. Retained updates are divided by 0.85 during training. At inference all updates run unscaled. This is a dense, per-example adaptation of the idea in Loop Dropout. The other arms do not use this mask. In `split` each projection receives twice as many parameters, so capacity can explain differences. The script uses activation recomputation for full gradients. Unit tests compare gradients with and without recomputation, check the two offsets separately, and verify identical inference for tied and shared offsets with identical values.

For selection, minimize the same held-out objective across completed runs. Keep the earlier checkpoint on ties. Report each development curve, including unsuccessful attempts. Evaluate the chosen editor, the original dense and LoRA controls and the earlier C4 editor on locked inputs. Compare routed and direct generation from identical trained weights. No external labels enter this selection. The first experiment was designed before training. The additional comparisons are exploratory.

## Transfer to dictation

[Liu et al.](https://arxiv.org/abs/2610.15056) study selecting a hypothesis or rewriting an N-best list. Our input is a single string, and the three decisions are keep, edit and suppress. The [GSR framework](https://arxiv.org/abs/2610.41292) separates reformulation from verbatim recognition. We measure word errors on raw recognition and exact preservation and edits on text independently. An exact-string score alone cannot establish semantic equivalence.

For local execution, [Staruch et al.](https://arxiv.org/abs/2612.01605) give a practical starting point for matching repeated phrases when proposing draft tokens. The local implementation must verify each draft token against the target model. A draft improves throughput only when its proposals are accepted.
