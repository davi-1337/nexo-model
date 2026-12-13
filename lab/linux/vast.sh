#!/usr/bin/env bash
# Deliberately separate from training and checkpoint recovery. No CLI on dry runs.
set -euo pipefail
usage() {
    echo "Usage: lab/linux/vast.sh {stop|destroy} INSTANCE_ID [--execute]" >&2
    exit 2
}
[[ $# -eq 2 || $# -eq 3 ]] || usage
case "$1" in stop|destroy) ;; *) usage ;; esac
[[ "$2" =~ ^[1-9][0-9]*$ ]] || usage
args=(uvx --from vastai==1.14.0 vastai "$1" instance "$2")
if [[ $# -eq 2 ]]; then
    printf 'Dry run only. %s\n' "${args[*]}"
    exit 0
fi
[[ "$3" = --execute ]] || usage
[[ "$(uname -s)" = Darwin ]] || { echo "Run this only on the controlling Mac." >&2; exit 2; }
# Destruction retains the provider's interactive confirmation.
exec "${args[@]}"
