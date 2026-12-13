#!/usr/bin/env bash
# Receive exactly one archive using a preconfigured SSH host alias and known host key.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $# -ne 4 || ! "$1" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ || ! "$2" =~ ^/[a-zA-Z0-9_./-]+\.tar\.gz$ || ! "$3" =~ ^[a-f0-9]{64}$ || ! "$4" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo 'Usage: lab/linux/pull.sh SSH_ALIAS /absolute/archive.tar.gz SHA256 LOCAL_NAME' >&2
    exit 2
fi
out=".local/v2/linux/received"
mkdir -p "$out"
dest="$out/$4.tar.gz"
[[ ! -e "$dest" && ! -L "$dest" ]] || { echo 'Use a new local archive name.' >&2; exit 2; }
temp=$(mktemp "$out/.partial.XXXXXX")
trap 'rm -f "$temp"' EXIT
scp -o BatchMode=yes -o StrictHostKeyChecking=yes "$1:$2" "$temp"
lab/linux/kit.sh cpu verify "$temp" "$3"
ln "$temp" "$dest"
printf 'Verified %s\n' "$dest"
