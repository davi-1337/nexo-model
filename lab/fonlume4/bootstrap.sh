#!/usr/bin/env bash
# Run on one 8-GPU host, in /workspace. Uses only anonymous public downloads.
set -euo pipefail
cd /workspace
mkdir -p fleurs cohere
rm -f fleurs.ready cohere.ready editor.ready voice.ready
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=index,name,memory.total --format=csv
python --version
fetch_file() {
    test -s "$2" || (curl -q -fLsS --proto '=https' --retry 4 --connect-timeout 20 --max-time 450 -C - -o "$2.part" "$1" && mv "$2.part" "$2")
}
wait_downloads() {
    local pid failure=0
    for pid in "$@"; do wait "$pid" || failure=1; done
    return "$failure"
}
(
    src=https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data
    downloads=()
    for lang in en_us pt_br; do
        fetch_file "$src/$lang/test.tsv" "fleurs/$lang.tsv"
        fetch_file "$src/$lang/audio/test.tar.gz" "fleurs/$lang.tar.gz" &
        downloads+=("$!")
    done
    wait_downloads "${downloads[@]}"
    sha256sum fleurs/*
    touch fleurs.ready
) >fleurs.log 2>&1 & fr=$!
(
    src=https://huggingface.co/CohereLabs/cohere-transcribe-2.0/resolve/e317dfd3fbb332e2478a9d8f6672a5a73731ce6b
    downloads=()
    for file in config.json processor_config.json tokenizer.json model.safetensors; do
        fetch_file "$src/$file" "cohere/$file" &
        downloads+=("$!")
    done
    wait_downloads "${downloads[@]}"
    python -B lab/fonlume4/stage.py cohere
    sha256sum cohere/*
    touch cohere.ready
) >cohere.log 2>&1 & asr=$!
(
    test -d textenv || python -m venv --system-site-packages textenv
    textenv/bin/python -m pip install --disable-pip-version-check --no-cache-dir -r lab/linux/nanbeige/requirements.txt
    textenv/bin/python -B lab/linux/nanbeige/train.py fetch --base /workspace/nanbeige
    textenv/bin/python -B -c 'import torch,transformers;print(torch.__version__,transformers.__version__,torch.cuda.device_count());assert torch.cuda.device_count()==8 and torch.cuda.is_bf16_supported()'
    touch editor.ready
) >language.log 2>&1 & txt=$!
(
    test -d speech_env || python -m venv --system-site-packages speech_env
    speech_env/bin/python -m pip install --disable-pip-version-check --no-cache-dir transformers==5.27.1 'soundfile>=0.13' scipy rapidfuzz
    speech_env/bin/python -B -c 'from transformers import CohereAsrV2ForConditionalGeneration as C;import torch,transformers;print(torch.__version__,transformers.__version__,torch.cuda.device_count())'
    touch voice.ready
) >speech.log 2>&1 & sp=$!
status=0
for task in "$fr" "$asr" "$txt" "$sp"; do wait "$task" || status=1; done
date -u
exit "$status"
