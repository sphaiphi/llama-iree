#!/usr/bin/env bash
# bench.sh -- decode throughput for a built artifact dir.
#   scripts/bench.sh <artifact-dir> [--iters N] [--device uri]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVER="${LLAMA_IREE_SERVER:-$ROOT/build/bin/llama-server}"
ART="${1:-}"
shift || true
ITERS=64
DEVICE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --iters) ITERS="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
if [ -z "$ART" ] || [ ! -e "$ART/llama_iree.json" ]; then
  echo "usage: $0 <artifact-dir> [--iters N] [--device uri]" >&2
  echo "error: $ART does not contain llama_iree.json" >&2
  exit 2
fi
[ -x "$SERVER" ] || { echo "error: $SERVER not built (run scripts/bootstrap.sh)" >&2; exit 2; }
PORT="${PORT:-8392}"
EXTRA=()
[ -n "$DEVICE" ] && EXTRA=(--device "$DEVICE")
"$SERVER" -m "$ART" --port "$PORT" -c 512 -np 1 --no-webui "${EXTRA[@]}" &
PID=$!
trap 'kill $PID 2>/dev/null || true' EXIT
for _ in $(seq 1 240); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  sleep 0.5
done
echo "==> $ITERS decode iterations (batch 1)"
time curl -sf "http://127.0.0.1:$PORT/completion" -H 'Content-Type: application/json' -d "{\"content\":\"bench\",\"predict\":$ITERS,\"seeds\":42}" | tail -1
echo "==> done"
