#!/usr/bin/env bash
# bootstrap.sh -- submodules + venv + configure. Idempotent.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VENV="${VENV:-.venv}"
BUILD="${BUILD:-build}"
TARGETS="${LLAMA_IREE_TARGETS:-cpu}"

lock() { sed -n "s/^$1 *= *\"\{0,1\}\([^\"#]*\)\"\{0,1\}.*/\1/p" deps.lock | head -1; }

IREE_RELEASE="$(lock iree_release)"
FORK_REF="$(lock fork_ref)"
TOK_REF="$(lock tokenizers_cpp_ref)"

echo "==> submodules (iree=$IREE_RELEASE, llama.cpp=$FORK_REF)"
git submodule sync --recursive
git submodule update --init --recursive

if [ -n "${FORK_REF:-}" ]; then
  if ! git -C third_party/llama.cpp describe --tags --exact-match 2>/dev/null |
       grep -qx "$FORK_REF"; then
    echo "    note: third_party/llama.cpp is not at $FORK_REF" >&2
  fi
fi

if [ ! -d "$VENV" ]; then
  echo "==> venv $VENV"
  python3 -m venv "$VENV"
fi
# shellcheck disable=SC1090
. "$VENV/bin/activate"

echo "==> python deps (export/)"
pip install --quiet --upgrade pip
pip install --quiet -e export/ pytest

echo "==> configure $BUILD (targets=$TARGETS)"
cmake -B "$BUILD" -G "${GENERATOR:-Ninja}" \
      -DCMAKE_BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}" \
      -DLLAMA_IREE_TARGETS="$TARGETS" \
      "$@"

cat <<EOF

Done. Next:
  . $VENV/bin/activate
  cmake --build $BUILD -j
  ctest --test-dir $BUILD -L unit --output-on-failure
EOF