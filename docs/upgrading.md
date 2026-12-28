# Upgrading / fork patch log

Every fork patch must be recorded here with a one-line reason (AGENTS.md hard
rule 10). The fork lives at `third_party/llama.cpp`, branch `iree/main`,
rebased (never merged) onto upstream tags via `scripts/sync-upstream.sh`.

## Current pin

- upstream tag: see `deps.lock` (`upstream_tag`)
- fork ref: see `deps.lock` (`fork_ref`)

## Patch log (newest fork ref first)

Format: one line per patch block, `file: symbol — reason`.

### <fork_ref> (current)

- `src/llama-model.cpp: llama_model_load` — route forward pass to
  `llama-iree.h` when `params.iree` is set; ggml path untouched otherwise.
- `src/llama-context.cpp: llama_context::process_batch` — batch hand-off to
  the runtime; `seq_add` returns an error instead of faking context shift.
- `src/llama.h: llama_model_params/llama_context_params` — append `iree_*`
  fields (present in every build, no `#ifdef` — AGENTS.md hard rule 4).
- `common/arg.cpp` — register `--iree*` options with `LLAMA_ARG_IREE_*`
  env aliases (docs/cli-options.md).
- `common/common.cpp: common_model_params_to_llama` — map the new fields.
- `tools/server/server-context.cpp` — reject `--cache-ram` /
  `--ctx-checkpoints` with the IREE backend.
- `CMakeLists.txt: option(LLAMA_IREE ...)` — build switch; fork must build
  with `LLAMA_IREE=OFF` (verified in CI, `build-noiree`).

## Bumping upstream

1. `scripts/sync-upstream.sh <tag>` — resolves conflicts in the fork only.
2. Re-run the matrix: build with and without IREE, all ctest labels.
3. Re-check option names and server defaults (`--cache-ram`,
   `--ctx-checkpoints`) against upstream changes.
4. Update the submodule pointer and `deps.lock` in one PR.
5. Add the new fork ref's patch lines above (re-verify each block still
   applies; drop lines for patches upstream absorbed).

## Bumping IREE

Never in the same PR as a llama.cpp bump (AGENTS.md hard rule 5).

1. Update the `third_party/iree` submodule tag + pip pins + `[iree]` in
   `deps.lock`.
2. Re-check target names in `runtime/CMakeLists.txt` (`iree::io::*`,
   `iree::modules::io::parameters`) and C API names (parameter
   index/provider functions) against the new tag.
3. Rebuild test artifacts; run `e2e`.