#!/usr/bin/env bash
# Each subcommand expects the locked inputs described in README.md.
set -euo pipefail
cd /workspace
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN
stage=lab/fonlume4
text=textenv/bin/python
speech=speech_env/bin/python
parallel() {
    local interpreter=$1
    shift
    "$interpreter" -B -m torch.distributed.run --standalone --nproc_per_node=8 "$@"
}
date -u
job=$1
shift
case "$job" in
    prepare)
        "$text" "$stage/stage.py" prepare "$@"
        ;;
    unpack)
        "$speech" "$stage/stage.py" speech
        "$speech" "$stage/voice_data/pack.py" unpack --out audio
        ;;
    extended)
        parallel "$text" "$stage/editor_train.py" --method drop --out extended --data extra "$@"
        ;;
    dense|lora|late|tied|split|drop)
        parallel "$text" "$stage/editor_train.py" --method "$job" --out "$job" --data editor "$@"
        ;;
    voice|clean)
        flag=()
        if [[ $job == clean ]]; then flag=(--clean-only); fi
        parallel "$speech" "$stage/voice_train.py" --out "$job" --data audio "${flag[@]}" "$@"
        ;;
    test-editor)
        weights=$1
        shift
        flags=(--data evaluation --weights "$weights" --out "results/$weights")
        if [[ $weights == c4 ]]; then flags+=(--previous); fi
        parallel "$text" "$stage/editor_evaluate.py" "${flags[@]}" "$@"
        "$text" "$stage/editor_evaluate.py" "${flags[@]}" --merge "$@"
        ;;
    test-voice)
        parallel "$speech" "$stage/voice_evaluate.py" --data audio --out results --weights "$@"
        ;;
    *)
        echo 'Expected prepare, unpack, dense, lora, late, tied, split, drop, extended, voice, clean, test-editor or test-voice' >&2
        exit 2
        ;;
esac
date -u
