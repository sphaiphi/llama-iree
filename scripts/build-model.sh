#!/usr/bin/env bash
# build-model.sh -- export + compile a model for llama-iree.
# Usage: scripts/build-model.sh <model> <out-dir> [iree-target]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$ROOT/.venv}"
if [ $# -lt 2 ]; then echo "usage: $0 <model|tiny-config-dir> <out-dir> [iree-target]" >&2; exit 2; fi
MODEL="$1"; OUT="$2"; TARGET="${3:-llvm-cpu}"
[ -f "$VENV/bin/activate" ] && . "$VENV/bin/activate"
mkdir -p "$OUT"
case "$MODEL" in */tiny-*|tiny-*) MODE_FLAG=(--tiny "$MODEL") ;; *) MODE_FLAG=(--hf "$MODEL") ;; esac
python -m llama_iree_export.cli build "${MODE_FLAG[@]}" --target "$TARGET" --decode-bs 1,2 --out "$OUT"
echo "artifacts in $OUT:"; ls -l "$OUT"
