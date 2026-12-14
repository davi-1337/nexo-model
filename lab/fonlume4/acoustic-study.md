# Matching the projection of a clean utterance

This extension was planned after the decoder-only and clean-control development runs. Test inputs and labels are excluded from selection. The primary comparison in [protocol.md](protocol.md) remains the original noisy student against the frozen recognizer.

The clean teacher made 109 word errors across the two languages and two conditions of the 128-clip development set. The best noisy student made 110. The clean control made 108. This is too little separation to conclude that the noise training helped. The development recordings are readings, so even a clear effect there might not transfer to conversations.

## A third model

The [August time-band mixer study](https://arxiv.org/abs/2608.30326) examines how much of an observed signal to preserve. [DASH](https://www.isca-archive.org/interspeech_2026/baik26_interspeech.html) uses multiple encoder representations to compare clean and noisy views. We test a smaller intervention at one boundary. The frozen encoder returns a sequence of 1,280-dimensional vectors. The frozen audio projection maps each to a 1,024-dimensional decoder input. A trainable 512-channel path uses the center frame and the mean of its two neighbors to add a bounded residual to this projection. Its output matrix starts at zero. A sigmoid gate controls how much to add. Each coordinate change is bounded by one quarter of that frame's original root mean square. This is a bound on the projection, with no corresponding guarantee on decoded text.

We retain the full decoder cross-attention updates and the same training pairs. In addition to the earlier token objective, we match the noisy student's adapted projections to the frozen teacher's clean projections. For each recording, divide total squared error by clean target energy on valid frames. Weight that term by 0.12. The decoder update peaks at 0.000005 and the projection path at 0.0005. A changed decoder learning rate and an extra objective prevent attributing a difference to the bridge alone. The same four checkpoints and the same macro development WER determine the choice. The branch is exploratory.

## Evaluation

Compare the clean control, original student, and projection variant with the same frozen base using the FLEURS scorer. Use the lowest macro development WER among these three trained models for the extra readings evaluation and the demonstration. Report the base even when its development performance is better. For an exact tie, choose the smaller checkpoint, then the original training order. The existing S8 recognizer is a separate baseline. Generate conversation counts locally for the original candidate and the demo choice. Compare only completed runs under matching inference conditions.

```sh
# Run from /workspace after bootstrap and unpack.
speech_env/bin/python -m torch.distributed.run --standalone --nproc_per_node=8 \
  lab/fonlume4/voice_train.py --data audio --out bridge --bridge --lr 0.000005
```
