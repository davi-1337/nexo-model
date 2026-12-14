# Longer spoken messages · C1

13 December 2026. A local experiment on Apple M4 Pro, MLX 0.32.5. The two public Fonlume 2 adapters stay separate. The goal here is a clearer draft with a useful level of detail, including conditions and uncertainty. Accent, grammar, transcription, editing and translation are different problems.

## Decision before training

The N2 prompt explicitly asks for a copy when the text is clean. Its training median was ten words. On a development probe the same checkpoint removed a stutter and left two conflicting values. Asking the unadapted model for polished prose sometimes added explanations after a plausible first paragraph. Increasing the token allowance did not resolve this. The changed system prompt alone left a withdrawn month in a long Portuguese utterance. One additional English probe was good.

* Continue the N2 LoRA from its released checkpoint, target loss only, non-thinking decoding. Train on original Portuguese, English and mixed drafts, with a small set of short NexoCorpus training controls. Never train from app history, personal messages, recognition replays, user examples or benchmark prompts. Reserve independent, newly authored development situations before fitting. The drafts here are synthetic, written for this experiment without speaker recordings, under the repository license. No claim of independent human ratings.
* Group every expansion of a scenario under the original key. Check normalized overlap of source, target and family. Freeze the development and fit manifests. Compare on development first, show failures as well as wins. A lower validation loss alone cannot qualify a model. The test partition of the clarity suite is held outside this work until a candidate is frozen.
* Evaluate N2 with its original checks, N2 with the revised instruction, C1 and a hybrid with local evidence for corrections. Use exact, protected-value errors and character distance to one reference for paired diagnostics. Use difference from copy on the edited subset. Require the new writing option to reduce median normalized distance to the development reference on disfluent items against the legacy system. Require no unsupported number changes reaching an automatic write. Probe explicit repairs, two scoped updates, never answering the speaker and preserving alternative futures. Keep editing in review when unsupported, ambiguous or untested.
* Record extension or rollback separately. No public claim about automatic text insertion from synthetic tests. Treat any failure as a reason to check downstream safeguards.

## References and limitations

* [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) uses shared repeated layers. The two loops need separate history. The local model uses MLX-LM with the [frozen conversion](https://huggingface.co/Xylolabs/Nanbeige4.3-3B-MLX-4bit/tree/ba34e6093c3b7342174bc1d9d10bb2f40cfec095). These experiments require no remote implementation.
* [PT-BR disfluencies and pragmatic uncertainty](https://aclanthology.org/2026.codi-1.5/) cautions against interpreting pauses and length as reliable evidence for certainty. Preserve explicit hedges and conditions. Removing all hesitation can change the commitment.
* [GSR-Bench](https://arxiv.org/abs/2610.41292) motivates separate checks for meaning, structure and added content. Single-reference exact scores punish good paraphrases and can conceal a critical change in one character. We do not claim a GSR score.
* [AgenticASR](https://arxiv.org/abs/2607.28175) motivates revision during streaming. We constrain local edits to audio already seen. Actions, tools and network access are outside the editor.
* [N2 recipe](../../research/corpus-card.md) gives the original attribution and domain limits. This follow-up adds longer messages and still lacks spontaneous, independently rated dictation.
