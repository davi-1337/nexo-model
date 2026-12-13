# Cohere Transcribe 2 adapter on CUDA

[train.py](train.py) trains a rank-four residual on the query and value projections of all eight decoder cross-attention blocks. It consumes an existing local copy of [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/e317dfd3fbb332e2478a9d8f6672a5a73731ce6b) and checks the [published weight digest](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/blob/e317dfd3fbb332e2478a9d8f6672a5a73731ce6b/model.safetensors). It performs no provisioning, upload or download.

Use Python 3.11+, PyTorch 2.8 with CUDA 12.8, Transformers 5.27.1 and a BF16-capable GPU. The default input folder is `/workspace/cohere`. Supply `config.json`, `processor_config.json`, `tokenizer.json` and `model.safetensors` from the same revision. Only the ASR tokenizer and frontend are used.

The manifest contains the 256 public [S3 training recordings](../../../research/large-protocol.md) in their original selected order. Each consecutive batch of four contains two `pt` and two `en` rows. Each row needs a distinct `id`, `split` set to `train`, `language`, `normalized` and a relative `wav` path beneath the manifest directory. Use 16 kHz mono PCM16. Include `pcm_sha256` to validate the uncompressed samples. The [speech data record](../../speech/DATA.md) identifies the public sources. Keep the manifest and recordings separate from any published adapter.

```sh
python -u train.py --base /workspace/cohere --manifest /workspace/train.jsonl --out /workspace/output
```

The script verifies weights, keeps the base in evaluation mode and trains 131,072 FP32 parameters with standard PyTorch Adam. Each residual adds twice the matrix product. The objective averages token loss within each utterance, then averages utterances. Only normalized text and EOS contribute. The six-token verbatim prompt conditions decoding. Padding contributes no loss. The seed is 315, learning rate 0.00015, global gradient clip 1.0 and dither zero.

The run writes `step32.safetensors`, `adapter.safetensors` at step 64 and `report.json` with input and output fingerprints, training losses, gradient norms and resource measurements. The files contain only trainable weights. Restarting from an optimizer checkpoint is unsupported. Use a different output folder for an independent run. The script checks frozen parameter versions and reads each adapter back before recording the digest. Loss on different batches cannot establish a quality improvement.

## CPU verification

With the local S3 artifacts present, run this from the model repository.

```sh
.local/v2/nano/env/bin/python -B lab/linux/cohere/check.py
```

[check.py](check.py) compares the full native model's parameter names, types and shapes on PyTorch's meta device with the 32 tensors in the S3 export. It also checks an invalid split, all 64 audio batches and transcript round trips. A separate two-layer random model tests the native load path, prompt masking, EOS, zero initial residual, gradient flow, frozen parameters, one optimizer step and lossless export on CPU. It never loads the full pretrained model.

## Comparing the two training runs

The tensor layout matches [the 6-bit MLX loader](../../large/large.py). Loading a BF16-trained update onto quantized weights is a transfer experiment. Compare the transferred adapter, the local adapter and the unmodified model on identical audio with the same decoder. Training also differs in random number generation, backend and Adam bias correction. PyTorch Adam corrects the moments. The MLX Adam used by S3 defaults to `bias_correction=False`. The two runs cannot isolate a precision effect. Report any change in word errors alongside omissions, insertions and the distribution of processing times.
