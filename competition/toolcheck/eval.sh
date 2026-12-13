#!/bin/bash
# Score one model: bash competition/toolcheck/eval.sh <base model or adapter Hub ID> <seed>
# Runs inside the Halo image on one GPU, installs nothing and writes to $TOOLCHECK_OUT (default: $TMPDIR/toolcheck).
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here"
export PYTHONPATH="$here/../..:${PYTHONPATH:-}"
python evaluate.py "$1" "$2" --out "${TOOLCHECK_OUT:-${TMPDIR:-/tmp}/toolcheck}" "${@:3}"
