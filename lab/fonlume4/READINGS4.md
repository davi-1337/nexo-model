# Paired audiobook evaluation

[readings4.py](readings4.py) compares the frozen Cohere Transcribe 2.0 base with **one** FonLume 4 checkpoint. It covers every recording in [MLS Portuguese test](https://huggingface.co/datasets/facebook/multilingual_librispeech/tree/2e83e61823b4c47dcbcb1980bb88601274127609/portuguese) (871) and [LibriSpeech test-other](https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/other/test) (2,939). Both are read speech. The Portuguese split does not identify Brazilian pronunciation. These are project measurements using known language, greedy decoding, the project's normalizer and a 192-token cap per audio chunk.

## Run

Use the existing speech environment from [bootstrap.sh](bootstrap.sh) with PyArrow installed. It needs Python 3.11+, PyTorch with Gloo and CUDA, Transformers 5.27.1, safetensors, tokenizers, NumPy, SoundFile, SciPy and RapidFuzz. Keep this directory beside [../linux/cohere](../linux/cohere). Run on one host with eight GPUs and a shared local filesystem. Choose the checkpoint folder by development criteria **before** testing.

~~~sh
cd /workspace
speech_env/bin/python -m pip install pyarrow
export GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
speech_env/bin/python -B lab/fonlume4/readings4.py fetch
speech_env/bin/python -B -m torch.distributed.run --standalone --nproc_per_node=8 \
  lab/fonlume4/readings4.py run --weights /workspace/voice --out /workspace/results/readings
~~~

`fetch` uses the original, SHA-256-locked [download and decode implementation](../linux/cohere/readings_test.py) for the two public test shards. To work offline, stage the locked `pt.parquet` and `en.parquet` in `/workspace/official` and omit that step. Override the directory with `--official` on both commands. The run defaults to `--data /workspace/audio` for the exact train and dev manifests and `--base /workspace/cohere` for the model. `--weights` must contain the completed training report and its numbered checkpoint folders. Use a fresh output directory for each evaluation.

Rank zero verifies both Parquet inputs, training manifests, base weights and decoder. It reads the test shards once in small blocks, decodes with eight CPU workers by default and writes temporary signed 16-bit PCM inside the private run directory. Plan for roughly 2 GB of free space. Each worker receives only its assigned reference metadata through Gloo. The workers map the same PCM file, load one model per GPU, switch adaptation off and on over a shared encoder output, and score both decodes. The 81 length-sorted batches of up to 48 clips are assigned round-robin across ranks. The existing decoder halves a batch on GPU memory exhaustion. The temporary file is removed after synchronization. A forcibly killed process may leave a scratch directory. Keep the full run directory private.

## Statistics and privacy

Share only **summary.json**. The private shards contain integer counts, pseudonymous speaker groups and sorted row positions. No reference text or predicted words are logged or written to the result files. Avoid sharing temporary data, private shards or original audio. The public report includes duplicate counts, hashes, corpus WER and CER, empty predictions, truncation counts, and paired differences in percentage points. Negative differences favor the candidate.

The audit rejects duplicate source IDs, repeated training PCM, exact test-to-train or test-to-dev PCM overlap, incomplete test coverage and mismatched shards. Repeated test PCM and normalized references are counted and retained. Repeated-row counts count occurrences beyond the first. Text intersections compare test references against both training and development, with a second check ignoring spaces. Training speaker identities are unavailable. Neither the audit nor reader grouping establishes independence from foundation-model pretraining.

The [metrics implementation](voice_metrics.py) draws 10,000 bootstrap replicates with seed 505. It samples readers with replacement within each corpus, using identical reader weights for each model. It sums counts before dividing by reference lengths. Intervals are 95% percentile intervals on corpus error rates and paired changes. A single reader yields no interval. A small reader pool weakens generalization.

To reproduce the summary on CPU, retain the complete private folder and the original scripts. Only NumPy is needed for aggregation. The tests use the full speech environment, synthetic waveforms and simulated model output, including a two-process CPU Gloo exercise.

~~~sh
python lab/fonlume4/readings4.py aggregate --out /workspace/results/readings
cd lab/fonlume4
python -B -m unittest -v test_readings4
~~~
