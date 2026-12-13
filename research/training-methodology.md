# How the adapters and editor were fitted

13 December 2026. Each study used a frozen backbone or fixed features. The [data map](datasets.md) distinguishes eligible pools from the examples actually used. The [registry](experiment-registry.md) identifies decisions made after earlier results, including the retrospective record of the A100 fits.

## Speech

All fits used Adam, four clips per update, two per language, and a gradient norm limit of one. Only the low-rank query and value updates learned. The loss covered transcript and end tokens. Mac checkpoint or strength selection minimized the unweighted mean of Portuguese and English corpus word error rates.

| Study | Decoder attention and rank | Seed and learning rate | Training and choice |
|---|---|---|---|
| [S1, Whisper Tiny](speech-protocol.md) | Self and cross, rank 8 | 137, 0.0005 | 256 updates. [Step 256](../lab/speech/results/chosen.json) beat 128. |
| [S2, Cohere Nano](nano-protocol.md) | Cross, rank 8 | 214, 0.0002 | 256 updates. [Step 128](../lab/nano/results/choice.json) beat 256. |
| [S3, Cohere Transcribe 2](large-protocol.md) | Cross, rank 4 | 315, 0.00015 | 64 updates. The [Mac fit](../lab/large/results/choice.json) selected 25% strength over 100%. The [A100 fit](results/cohere-training.json) inherited 25% for evaluation. |

[S1](../lab/speech/model.py) lowercased the reference, capitalized its first character, appended a period and averaged loss across supervised tokens. [S2](../lab/nano/study.py) and S3 used normalized references and weighted utterances equally. S3 compared updates fitted on a six-bit Mac model and a BF16 A100 model. Initialization, backend and Adam bias correction also differed.

## Text

**[E4](results/edit-214.json)** ranked a maximum of twelve drafts including copy. Unreachable targets defaulted to copy. The [trainer](../v2edit/train.py) used only rows with alternatives, 20 supervised epochs, then ten more with supervision or [expected reward](reinforcement-learning.md). Selection used the development proposals without the ambiguity veto. The veto applied at inference. A new branch had to add three utility points without changing more clean messages. Seed 214 selected the expanded supervised lexical model at threshold 0.85. Seeds 215 and 216 checked stability.

**[G1](results/rewrite-state.json)** and **[N1](results/nanbeige-training.json)** each used one pass, seed 214, rank eight, learning rate 0.00008 and answer plus end-token supervision. [Qwen3-1.7B](../v2edit/rewrite.py) used MLX Adam, batches of six and the last eight layers. Step 167 had lower development loss than step 83. [Nanbeige4.3-3B](../lab/linux/nanbeige/README.md) used AdamW, batches of 16 and four shared blocks. Step 63 minimized development loss among eight checks. G1 averaged per message and N1 per supervised token. Use the [decoded outputs](evaluation-protocol.md) for comparisons across models.

**[N2](results/nanbeige-n2-training.json)** retrained the same four physical blocks for three passes, seeded at 214 with reshuffles at 215 and 216. AdamW used a constant 0.0002 rate, no weight decay, a norm limit of 1 and batches of eight. Of 375 steps, the lowest validation cross-entropy was 0.05680 at 321, compared with 0.50658 before training. The sampling unit stayed a text pair. There were 2,997 exposures and 999 distinct pairs. N2 satisfied the [research selection rule](experiment-registry.md) on development with 33 fixes versus 7, 56 copies versus 46 and five flags versus eight. There were multiple simultaneous changes and only one training seed. This is not an attribution study.
