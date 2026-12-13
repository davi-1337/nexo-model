# Text pilot report · 13 December 2026

The adapter reduced text distance against untuned Qwen2.5, but deterministic cleanup exactly matched all synthetic references. The generator and rule baseline share the same corruption grammar. A zero score here says very little about spontaneous speech. The adapter is unsafe for automatic insertion.

## Results

Values are mean normalized character edit distance and the number of outputs with wrong or extra digit sequences. Score all cases including empty strings. The raw column is synthetic input, not audio recognition. We used greedy decoding up to 48 tokens with the same prompt for the base and adapter.

| Development slice | Raw | Rules | Qwen2.5 4-bit | Reloaded adapter | Paired change vs base, 95% CI |
|---|---|---|---|---|---|
| PT-BR, 30 | .2579 / 10 | 0 / 0 | .6910 / 10 | .0344 / 0 | −.6566 [−.7380, −.5676] |
| English, 30 | .2094 / 10 | 0 / 0 | .2608 / 5 | .0454 / 0 | −.2154 [−.3796, −.0772] |
| Mixed, 20 | .4096 / 10 | 0 / 0 | .6450 / 7 | .0637 / 1 | −.5813 [−.6816, −.4837] |

Each interval uses 10,000 paired resamples of ten template families with seed 42, retaining all within-family rows. It describes this narrow synthetic sample. Ordered digit checks miss changes to intent. Among 80 rows the adapter missed 15 exact references. Inference medians were 101, 88 and 97 ms respectively, with a 423 ms load plus probe and 1.115 GB peak MLX allocation. Timings exclude audio, display and user correction.

| Public benchmark, six held-out families | Raw | Rules | Export | Median inference |
|---|---|---|---|---|
| PT-BR, 18 | .2555 / 6 | 0 / 0 | .0211 / 0 | 124 ms |
| English, 18 | .2264 / 6 | 0 / 0 | 0 / 0 | 108 ms |
| Mixed, 18 | .3132 / 6 | 0 / 0 | .0172 / 0 | 115 ms |

This public split was generated and audited with the corpus. We measured the fixed final checkpoint after its development run. It lost two hedges and changed four questions into statements even though all digits matched. There is no sealed human challenge here.

| Synthetic source | Adapter output |
|---|---|
| Se der, imprime 61, quer dizer, 10 etiquetas | Se der, imprime 10 etiquetas. |
| Print 61, sorry, 10 labels if possible | Print 10 labels. |
| Até agora li 30 capítulos. | Ainda não li 30 capítulos. |
| Talvez a banda toque 15 songs. | A banda toque 15 songs. |

## Experiment and controls

Training code 1df66b4, reproduction targets e07d238. M4 Pro, 24 GiB, macOS 26.7, MLX 0.32.5, mlx-lm 0.32.2. Python 3.12 via uv. Seed 42, fixed shuffle, no dropout, 540 examples plus four wrapped examples, 68 Adam updates, constant learning rate 0.0001, norm cap 1, batch 1, accumulation 8. Each sequence is shorter than 512 tokens. Only assistant content and the terminal im_end receive loss. See the [card](model.md) for trainable weights.

The one-example loss went from .003123 to .0000106 in eight steps. Resuming for two steps with the optimizer and deterministic index reproduced the uninterrupted ten-step run with maximum parameter difference zero. To resume a matching full run, use `uv run --offline python lab.py train --resume --steps 68` from an earlier checkpoint with the original settings. Multi-file saves are not crash-atomic. Only resume from a complete checkpoint. The seed and fixed sampler order reconstruct the sequence with dropout disabled. A separate 16-step eight-example pilot with accumulation two reached .1205 mean token loss on the first nine dev rows. Shuffling targets instead gave .8019.

The final training loop took 43.19 s (0.012 h), 128.8 response tokens/s and 1.204 GB peak MLX allocation. Mean per-example validation loss on those nine rows fell from .5032 to .1919. A clean checkout with the base download cache restored reproduced SHA-256 c9fe0e1ea614da475e770b8edc32a2ea442534d385ab7d5bbb7403e671f230b6. No remote compute was used. The public export contains the delta and requires the exact 4-bit base.

The eight-row untuned screen gave mean PT-BR, English and mixed distances of .7356, .3571, .5577 for Qwen2.5 and .3448, .6905, .4038 for Qwen3 with thinking disabled. Both had three numeric failures. This small screen did not establish a best backbone. The Qwen3.5 and Refiner comparisons were interrupted. We did not run preference optimization because no independently verified pairs exist. The next test should add independent polarity, hedge and conditional examples, then measure conservative fallback on spontaneous audio. No human acceptance times, real-audio gains, prefix ablations or native inference performance were measured in this experiment.
