# Training on spoken layout and successive corrections

## Motivation and timing

This is an exploratory extension to the [loop study](loop-study.md) on 14 December 2026. It follows the first six training runs, before scoring their external predictions. One development input contained a spoken request for a line break. The truncated editor left the command in the text. The two-pass dropout editor introduced line breaks but also printed the command. In another example a change of quantity led to a change of verb tense. These observations inform data design, so the development score is an adaptive selection statistic.

## Locked comparison

The minimum original development loss was 0.198566 for pass dropout, compared with 0.198619 for separate offsets. With one seed this gap is too small to establish a reliable advantage. The shared update also uses half the projection parameters. The split model's report survived the interruption of the first rental, but the winning snapshot for that arm did not finish copying. It remains a development comparison only.

Start a fresh copy of the original base. Use exactly the `drop` procedure, including the 0.85 survival probability, three epochs, selection schedule in fractions of an epoch, and original development data. The only intervention is adding the [Cadence training examples](extension/README.md). The larger corpus entails more optimization steps and changes minibatch order. This comparison cannot isolate content from additional compute.

| Corpus | Pairs for training | Pairs for development |
|---|---:|---:|
| Original | 5,136 | 464 |
| With Cadence | 7,550 | 464 |

The combined training SHA-256 is `6be4b5b693d8c14058dffc3b15c6d95fb40b4c6983357fb59f06ea6146b7acad`. The development SHA-256 remains `3cdf2ef314569cd5c04e451d10d66bc39b3ea9ee29579dd0e91031d388ba5fda`. These hashes cover the source records before tokenization.

## Decision and limitations

Select the lower minimum development objective between the best original editor and the extension. Break exact ties in favor of the earlier training run. Keep the original protocol's copy, correction and word-loss checks. Score both versions alongside the earlier C4, the original truncated dense model and rank-eight control. Report direct and routed generation separately. The [protocol](protocol.md) defines the release criteria. No application-specific routing or parameter changes will depend on test labels.

The acoustic selection is separate. Compare clean-only, corrupted input and the [temporal residual](acoustic-study.md) at the same four checkpoints on the same data. Keep the corrupted model as the primary acoustic robustness comparison irrespective of the development winner.
