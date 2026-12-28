#!/usr/bin/env bash
# sync-upstream.sh -- rebase the llama.cpp fork onto a new upstream tag.
#   scripts/sync-upstream.sh b12000
# AGENTS.md hard rule 6: never merge upstream into the fork.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FORK="$ROOT/third_party/llama.cpp"
LOCK="$ROOT/deps.lock"
if [ $# -ne 1 ]; then echo "usage: $0 <upstream-tag>   (e.g. b12000)" >&2; exit 2; fi
TAG="$1"
lock() { sed -n "s/^$1 *= *\"\{0,1\}\([^\"#]*\)\"\{0,1\}.*/\1/p" "$LOCK" | head -1; }
OLD_REF="$(lock fork_ref)"
NEW_REF="iree-${TAG#b}-v1"   # b12000 -> iree-12000-v1
cd "$FORK"
git fetch origin "refs/tags/$TAG:refs/tags/$TAG" 2>/dev/null || git fetch https://github.com/ggml-org/llama.cpp.git "refs/tags/$TAG:refs/tags/$TAG"
git fetch origin "$OLD_REF" 2>/dev/null || true
echo "==> rebasing $OLD_REF onto $TAG"
git checkout -B "$NEW_REF" "$OLD_REF"
if ! git rebase --onto "$TAG" "$(git merge-base "$OLD_REF" "$TAG")" "$NEW_REF"; then
  echo "rebase stopped; resolve conflicts in the fork only, then: git rebase --continue" >&2
  exit 1
fi
echo "==> tagging $NEW_REF"
git tag -f "$NEW_REF"
cd "$ROOT"
sed -i "s/^fork_ref *= *\"[^\"]*\"/fork_ref = \"$NEW_REF\"/" "$LOCK"
sed -i "s/^upstream_tag *= *\"[^\"]*\"/upstream_tag = \"$TAG\"/" "$LOCK"
git add "$LOCK" third_party/llama.cpp
echo
echo "Done. Before opening the PR:"
echo "  1. scripts/bootstrap.sh && cmake --build build -j"
echo "  2. ctest --test-dir build -L unit --output-on-failure"
echo "  3. ctest --test-dir build -L export --output-on-failure"
echo "  4. ctest --test-dir build -L e2e --output-on-failure"
echo "  5. no-IREE build: cmake -B build-noiree -G Ninja -DLLAMA_IREE=OFF -DLLAMA_IREE_BUILD_UPSTREAM_TESTS=ON"
echo "  6. check option names / server defaults (docs/cli-options.md)"
echo "  7. record the new patch lines in docs/upgrading.md"
