#!/usr/bin/env bash
# Run from this checkout. The root uv environment contains Mac-specific dependencies.
set -euo pipefail
cd "$(dirname "$0")/../.."
usage() {
    printf '%s\n' "Usage: lab/linux/kit.sh {cpu|cuda} {setup|doctor|fetch|start|resume|check|export|snapshot|restore|verify} [arguments]" >&2
    exit 2
}
[ "$#" -ge 2 ] || usage
case "$1" in
    cpu) backend=cpu ;;
    cuda) backend=cu132 ;;
    *) usage ;;
esac
device=$1
shift
envdir=".local/v2/linux/$device"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TOKENIZERS_PARALLELISM=false
if [ "$1" = setup ]; then
    [ "$#" -eq 1 ] || usage
    [ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] || { echo 'Setup targets Linux x86_64.' >&2; exit 2; }
    if [ -n "${EDIT_PYTHON:-}" ]; then echo 'Unset EDIT_PYTHON before setup.' >&2; exit 2; fi
    if [ ! -x "$envdir/bin/python" ]; then
        uv venv --python 3.12.16 "$envdir"
    fi
    uv pip sync --require-hashes --only-binary=:all: --torch-backend "$backend" \
        --python "$envdir/bin/python" "lab/linux/$device.txt"
    uv pip check --python "$envdir/bin/python"
    set -- doctor
fi
python_bin="${EDIT_PYTHON:-$envdir/bin/python}"
[ -x "$python_bin" ] || { echo "Run lab/linux/kit.sh $device setup first." >&2; exit 2; }
if [ "$1" = fetch ]; then
    [ "$#" -eq 1 ] || usage
    "$python_bin" -B lab/corpus/build.py --fetch
    "$python_bin" -B -m v2edit.base
    exit 0
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$python_bin" -B lab/linux/runner.py "$device" "$@"
