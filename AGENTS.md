# AGENTS.md

Instructions for AI coding agents working in this repository. Read this before editing.
Humans: see README.md.

## 1. Project in one paragraph

`llama-iree` makes llama.cpp run the model forward pass with IREE instead of ggml.
llama.cpp (a fork, `third_party/llama.cpp`, branch `iree/main`) keeps tokenizer, sampling,
grammar and `llama-server`. All IREE code lives in `runtime/` (`libllama-iree`) behind a
plain C header, `runtime/include/llama-iree.h`. Models are exported offline by the Python
package in `export/` (HF transformers → MLIR → `model.vmfb`, safetensors → `model.irpa`,
plus `vocab.gguf` and `llama_iree.json`).

## 2. Where code goes

| You are changing… | Edit here | Never here |
|---|---|---|
| IREE calls, sessions, parameters | `runtime/src/` | the fork |
| Batch splitting, bucket padding, page table | `runtime/src/batch_split.cpp`, `kv_pages.cpp` | the fork |
| The fork ↔ runtime interface | `runtime/include/llama-iree.h` (+ ABI bump) | ad-hoc symbols |
| CLI option parsing | fork `common/arg.cpp`, `common/common.{h,cpp}` | `runtime/` |
| Model wrappers (Step modules) | `export/llama_iree_export/models/` | `runtime/` |
| Quant converters, `QLinear4` | `export/llama_iree_export/quant/` | `runtime/` |
| Artifact fields | `schemas/llama_iree.schema.json` + `meta.py` + `config.cpp` together | only one side |
| Pinned versions | `deps.lock` (+ submodule pointer in the same PR) | hard-coded in CMake |

## 3. Commands

Setup:
```bash
git submodule update --init --recursive
python -m venv .venv && . .venv/bin/activate && pip install -e export/ pytest
```

Build:
```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Test (run the narrowest label that covers your change, then `unit` + `e2e` before finishing):
```bash
ctest --test-dir build -L unit      --output-on-failure
ctest --test-dir build -L export    --output-on-failure
ctest --test-dir build -L e2e       --output-on-failure
ctest --test-dir build -L tokenizer --output-on-failure   # needs -DLLAMA_IREE_TOK_HF_DIR=...
python -m pytest -q tests/export                         # faster loop for export/
```

Fork must still build without IREE (required for any fork change):
```bash
cmake -B build-noiree -G Ninja -DLLAMA_IREE=OFF -DLLAMA_IREE_BUILD_UPSTREAM_TESTS=ON
cmake --build build-noiree -j && ctest --test-dir build-noiree
```

Debug a compiled module outside llama.cpp:
```bash
cmake --build build --target iree-run-module
./build/iree/tools/iree-run-module --module=model.vmfb --device=local-task \
  --parameters=model=model.irpa --function=decode_bs1 --input=...
```

## 4. Hard rules

1. **Keep the fork diff small.** Every fork change is wrapped in `#ifdef LLAMA_USE_IREE`
   or a `# --- llama-iree patch: begin/end ---` block. If one change needs more than about
   50 lines in the fork, move the logic into `runtime/` and call it.
2. **No IREE headers in the fork.** The fork includes only `llama-iree.h`.
3. **C ABI is stable.** Only append fields to structs. Any change to `llama-iree.h`
   bumps `LLAMA_IREE_ABI_VERSION`.
4. **`llama.h` public structs must not depend on `#ifdef`.** `iree_*` fields in
   `llama_model_params` exist in every build.
5. **One IREE version.** Compiler (pip) and runtime (submodule) must match `deps.lock`.
   Never bump IREE and llama.cpp in the same PR.
6. **Never merge upstream into the fork.** Rebase `iree/main` onto an upstream tag.
7. **Never commit artifacts or weights:** `*.vmfb`, `*.irpa`, `*.gguf`, `*.safetensors`,
   `models/`. Tests generate a tiny random model.
8. **The artifact contract changes in three places at once:** schema, `export/.../meta.py`,
   `runtime/src/config.cpp`. Bump `schema_version` on breaking changes.
9. **Do not weaken tests to make them pass.** Token IDs must match HF exactly. Dequantized
   weights must match the source library exactly. Only logits use a tolerance.
10. **Record every new fork patch** with a one-line reason in `docs/upgrading.md`.

## 5. Common tasks

### Add a CLI option
1. Add the field to `common_params_iree` in `common/common.h`.
2. Register it in `common/arg.cpp` with `.set_env("LLAMA_ARG_IREE_...")`.
3. Map it in `common_model_params_to_llama()` (or context params).
4. Validate it in the library (IREE path in `llama-context.cpp`), not only in the CLI.
5. Update `docs/cli-options.md` and the README table.

### Add a model family
1. Add `export/llama_iree_export/models/<family>.py` with a `Step` wrapper that reuses the
   transformers submodules and takes the KV cache as explicit tensors.
2. Export the standard functions (`prefill_bsN`, `decode_bsN`) with the same signature as
   Llama.
3. Add a tiny config in `tests/fixtures/tiny-<family>/` and an e2e logits test.
4. Check parameter names: every `#stream.parameter.named` in the MLIR must exist in the IRPA.

### Add a quantization format
1. Write a converter in `export/llama_iree_export/quant/` that outputs the standard layout:
   `qweight` (uint8, low nibble = even input column), `scales` (graph dtype), `zeros` (uint8).
2. Add a pytest that compares your dequantization with the library's own, **bit-exact**.
3. Run the fusion check (`--compile-to=flow`): dequant and matmul in the same dispatch.
4. Refuse unsupported variants with `NotImplementedError`. Never approximate silently.

### Bump llama.cpp upstream
1. `scripts/sync-upstream.sh <tag>`. Resolve conflicts in the fork only.
2. Build with and without IREE; run all labels.
3. Re-check option names and server defaults (`--cache-ram`, `--ctx-checkpoints`).
4. Update the submodule pointer and `deps.lock` in one PR.

### Bump IREE
1. Update the submodule tag, pip pins and `[iree]` in `deps.lock`.
2. Check target names in `runtime/CMakeLists.txt` (`iree::io::*`, `iree::modules::io::parameters`)
   and C API names (parameter index/provider functions).
3. Rebuild test artifacts; run `e2e`.

## 6. Known gotchas

| Area | Gotcha |
|---|---|
| Weights | IREE loads raw bytes: the graph dtype must equal the file dtype |
| Weights | Tied embeddings: `lm_head.weight` may be absent from the file |
| compressed-tensors | int4 values stored with +8 offset |
| GPTQ v1 | `qzeros` store `zero - 1`; `desc_act=True` is rejected |
| AWQ | Columns packed as `[0,2,4,6,1,3,5,7]`; undo with `[0,4,1,5,2,6,3,7]` |
| FP8 | AMD MI300 uses FNUZ, llm-compressor writes OCP `e4m3fn`: re-encode, don't reinterpret |
| Vocab | `n_vocab` (logit width) can exceed the tokenizer size; pad as `[PADn]` / UNUSED |
| Server | Batches mix prefill and decode; split them, then restore logits in batch order |
| Server | `seq_add` (context shift) is unsupported; return an error, don't fake it |
| Threads | One IREE session per `llama_context`, called only from the decode thread |
| ggml | Tensor dims are innermost-first (`ne[0]`); MLIR shapes are outermost-first |
| IREE VM | `iree_vm_list_create` reserves capacity but `count` stays 0; `..._set_buffer_view_retain` at index 0 then fails "out of bounds". Use the `push_*` variants (they resize). Silent failure = invoke with 0 inputs |
| IREE VM | Output buffer views are only valid while the invoke's buffers live; copy rows out before releasing lists/buffers |
| ctypes | Keep a reference to every `CFUNCTYPE` instance you pass to C; `log_fn(cb)` (the call result) lets Python free the trampoline -> SEGV inside the library's first callback |

## 7. Coding style

- C/C++: C++17, 4-space indent, follow llama.cpp style in the fork. Use `IREE_RETURN_IF_ERROR`
  inside `runtime/`; convert IREE status to an error string at the C ABI boundary.
  Never throw across the C ABI.
- Log with llama.cpp's `LLAMA_LOG_*` in the fork, and a callback-based logger in `runtime/`.
- Python: 3.10+, type hints, `ruff` + `black`. No network access in tests.
- Keep functions small; put format-specific logic in its own file.

## 8. Before you finish

- [ ] Code is in the right place (section 2).
- [ ] Narrow tests pass, then `unit` and `e2e`.
- [ ] Fork changes: `no-iree` build passes and `docs/upgrading.md` updated.
- [ ] ABI or schema changed: version bumped on both sides.
- [ ] No artifacts or weights added to git.
- [ ] README / docs updated if user-visible behaviour changed.
- [ ] PR description lists which test labels you ran.

## 9. Don't

- Don't call IREE from `common/`, `tools/` or `ggml/`.
- Don't add new submodules or Python dependencies without updating `deps.lock`.
- Don't enable `--cache-ram`, `--ctx-checkpoints` or context shift until the state API
  and RoPE re-rotation exist.
- Don't download models in CI tests; use `tests/fixtures/`.
- Don't guess API names. Check them in `third_party/iree` and `third_party/llama.cpp` at
  the pinned commits.

