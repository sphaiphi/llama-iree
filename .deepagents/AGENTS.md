# Project memory: llama-iree

Machine/environment facts for working in /mnt/sdb/git/llama-iree.
Repo conventions live in the committed AGENTS.md at the repo root.

## Test environment

- Test venv: `.venv-test` (Python 3.12) with pytest, numpy, safetensors,
  `iree-base-compiler==3.15.0`. The export package pin
  (`3.15.0rc20261212`, from deps.lock) is NOT on PyPI, so install with
  `pip install --no-deps -e export/` and add deps manually.
- Run e2e/pytest with `export PATH="$PWD/.venv-test/bin:$PATH"`.
- Build dirs: `build/` (IREE=ON Release, configured with
  `-DIREE_ENABLE_LIBBACKTRACE=OFF -DPython3_EXECUTABLE=$PWD/.venv-test/bin/python`),
  `build-noiree/` (LLAMA_IREE=OFF + upstream tests), `build-asan/`.
- Known environmental failures (not regressions): build-noiree has 3
  (`test-tokenizers-ggml-vocabs`, `test-conversion-fp8`, `test-kv-cache-scales` —
  missing Git LFS vocabs, system numpy/torch). deps.lock pins IREE
  3.15.0rc20261212 but the submodule is v3.11.0 → version warning only
  (`LLAMA_IREE_STRICT_VERSIONS=OFF` by default).

## Test gating (do not "fix" by weakening)

- e2e-logits skips (77) while the tiny model uses the placeholder graph
  (`dense<0.0>`); real-trace comparison lands with the full exporter.
- e2e-cli / e2e-server skip (77) via tests/e2e/fork_check.py because
  third_party/llama.cpp is plain upstream — the `--iree-*` flags and fork
  patches have not landed yet.
- ctest SKIP_RETURN_CODE 77 is set for these; a skip is a pass.

## llama-bench on IREE (working, 2027-01-01)

- The fork patches HAVE landed in third_party/llama.cpp (working tree, not
  committed): `--iree-config/-module/-weights/-device/-max-ctx` in
  common/arg.cpp + common/common.h, model load in src/llama-model.cpp,
  eval in src/llama-context.cpp, and llama-bench flags in
  tools/llama-bench/llama-bench.cpp. `--iree-list-devices` works.
- Command that works (functiongemma-270m-it, llvm-cpu, local-task):
  `./build/bin/llama-bench --iree-config models/functiongemma-270m-it/llama_iree.json --iree-device local-task -p 128 -n 64 -r 5`
  → pp128 ≈ 8.5 t/s, tg64 ≈ 18.8 t/s (16 threads). Artifacts were built by
  tests/spike/build_fg_artifact.py (iree-turbine trace + iree-compile);
  weights are now EXTERNALIZED (see "Weights externalized" section below):
  vmfb is code-only, irpa carries the weights, runtime binds via
  io_parameters.
- ROOT CAUSE of the decode-path SEGV (found 2027-01-01): eval.cpp's
  cache-less (i64) prefill path memcpy'd int32 token rows into the int64
  buffer, leaving every other i64 slot's high 32 bits as stack garbage.
  The kernel then computed ids[i]*640 with garbage high bits → wild weight
  address → SEGV in elementwise_broadcast_128x640_i64xf32. Fix: widen
  element-by-element (padded_ids64[i] = tokens[i]), same for positions.
  The decode path already did this correctly.
- Diagnostic method that nailed it: TEMP fprintf in make_i64_view showing
  the buffer content right after the memcpy (first=883758240843111 =
  0x323c6_00034567: low32=correct token, high32=garbage). Also compare
  against `iree-run-module --module=... --function=decode_bs1` which runs
  the SAME vmfb fine — that isolates runtime bugs from module bugs.
- The IREE submodule (third_party/iree @ iree-3.15.0rc20261212) had
  TEMP diagnostics in block_processor.c/task_queue.c during this hunt;
  they were reverted with git checkout. Stale root-owned index.lock files
  (zero bytes) keep appearing in .git/ and .git/modules/ — remove them
  when git complains (no git process is running).
- Pre-existing e2e failures (NOT regressions): e2e-cli fails because
  `-no-cnv` is registered only for LLAMA_EXAMPLE_COMPLETION in
  common/arg.cpp (fork bug); e2e-server fails because
  tests/fixtures/tiny-llama has only config.json (no model artifacts).

## Weights externalized from vmfb into irpa (2027-01-01, goal 2)

- `model.vmfb` for functiongemma-270m-it is now 0.3 MiB (was 1.74 GB with
  embedded weights); `model.irpa` (1.74 GB, 237 HF-named params) carries all
  weights. Runtime binds them through the `io_parameters` user module
  (session.cpp passes `{params_module, module_}`; params.cpp provider
  registered under scope "").
- KEY FINDING: `--iree-parameter-export=<file>` alone does NOT externalize
  weights in the default pipeline: FoldGlobals' `inlineConstantGlobalLoads`
  inlines+deletes weight globals as arith.constants BEFORE the export pass
  runs (verified on IREE's own e2e test at 3.15.0rc20261212; the pass is in
  `--print-pipeline-passes` but never fires). The working mechanism is
  turbine-side: `iree.turbine.aot.params.externalize_module_parameters(model)`
  before tracing → globals become `#flow.parameter.named` → vmfb imports
  `io_parameters.load` and the runtime module supplies the data.
- Turbine's builder falls back to scope "model" when `external_scope=""`;
  the spike strips it post-export (`_strip_param_scope` in
  build_fg_artifact.py) so refs are unscoped `#flow.parameter.named<"X">`,
  matching the empty-scope provider. `iree-run-module --parameters=<file>`
  (no `scope=`) registers the same empty scope.
- compile.py `compile_module(..., irpa_path=...)` appends
  `--iree-parameter-export` (harmless for inlined globals; catches any that
  survive); export.py passes `out_dir/model.irpa`.
- Rebuild artifacts with `tests/spike/build_fg_artifact.py --out
  models/functiongemma-270m-it` (~90 s total); verify with
  `./build/eval_driver models/functiongemma-270m-it` (prefill+decode logits,
  no missing-parameter errors) and llama-bench (pp128 8.96 / tg64 21.34 t/s,
  same as embedded-weight build). llama-bench statically links
  libllama-iree.a → rebuild `llama-iree` target + llama-bench after runtime
  changes, not just the shared lib.
- `iree-dump-module --output=metadata` shows rodata sizes (weight blobs
  would be ~MB); `iree-dump-parameters --parameters=file.irpa` lists archive
  entries. Both need `export PATH="$PWD/.venv-test/bin:$PATH"`.
- TARGET-INDEPENDENCE of the archive (goal 3): `--iree-parameter-export`
  now writes to a TEMP SCRATCH archive in both compile.py
  (`_merge_scratch_archive`) and build_fg_artifact.py; the scratch is only
  merged when every entry matches the canonical archive's names/shapes/bytes,
  else discarded. Verified: tiny model exported for llvm-cpu vs vmvx gives
  byte-identical model.irpa; functiongemma irpa sha256 stable across
  rebuilds (d35ab4bacb8e05ed). Registered backends on this compiler:
  cuda, llvm-cpu, metal-spirv, rocm, vmvx, vmvx-inline, vulkan-spirv
  (plain "vulkan" is NOT registered — use vmvx/vulkan-spirv in tests).

## Debugging recipe that worked for C-ABI/ctypes bugs

1. Reproduce in a minimal pure-C driver first: separates runtime bugs from
   FFI/test bugs (the wild-pointer SEGV turned out to be Python-side).
2. stderr ordering lies (buffering + ASan output): a frame-0 in ASan may not
   be the first fault. Trust instrumented fprintf prints placed by hand,
   rebuilt with `cmake --build build --target llama-iree-shared -j`.
3. ASan on a non-ASan .so still works:
   `LD_PRELOAD=$(gcc -print-file-name=libasan.so) ASAN_OPTIONS=detect_leaks=0 ...`
   (no gdb on this machine).
4. Bisect ctypes call shapes (null vs real args, silent vs printing
   callbacks) to isolate triggers.

## iree-turbine spike (2026-12-30): HF transformers -> IREE WORKS for gemma3

Verified on this machine with `/mnt/sdb/model/google/functiongemma-270m-it`:
- `iree-turbine` 3.9.0 (PyPI, no version pin) + torch 2.9.1 (CPU wheel from
  download.pytorch.org/whl/cpu) + transformers 4.57.3 installed into
  `.venv-test` via `uv pip install --python .venv-test/bin/python`.
  NOTE: `iree-base-runtime==3.15.0rc20261212` does NOT exist on PyPI; the
  venv's `iree.runtime` Python bindings are older than the 3.15.0rc compiler,
  so `VmInstance`/`Config` signatures mismatch — run vmfbs with the
  `iree-run-module` binary instead of the Python system API.
- `aot.export(wrapper_module, example_inputs)` on the real HF
  `Gemma3ForCausalLM` (attn_implementation="eager", float32) traced in ~20-34 s
  and produced 7120-line torch-dialect MLIR with all 274 weights embedded as
  `dense_resource` constants. `iree-compile --iree-input-type=torch
  --iree-hal-target-backends=llvm-cpu` compiled it in ~24 s (vmfb ~1.7 GB since
  weights are inline; use `--iree-external-processor`/parameter export or the
  runtime parameter index for production).
- Numerics vs eager torch: max abs diff 4e-4, identical argmax and top-5,
  correct greedy token. Prefill-only so far (no KV-cache-in/out decode step yet).
- `iree-run-module` truncates outputs at 1024 elements by default; use
  `--output_max_element_count=N`.
- Wrapper must call the full causal LM (`self.m(input_ids=...)`), not
  `self.m.model(...)` (no `.logits` on the base model).
- Spike files removed; reproducible recipe above. The repo's own compile.py
  placeholder + missing gemma3 wrapper + missing llama.cpp fork patches remain
  the blockers for `llama-bench --iree`.

### Decode-step with explicit KV (validated numerically, 2026-12-30)

- Contract that works: `decode(ids[1,1], pos[1,1], k[NL,1,S,D], v[NL,1,S,D])`
  builds a fresh `DynamicCache(config=cfg)`, `cache.update(k[i], v[i],
  layer_idx=i)` per layer, runs the model, returns `(logits, k_new, v_new)`
  (stacked over layers). NO cache mutation; fresh-cache-per-call is
  deterministic and matches full-prefill logits (maxdiff ~8e-4 over 2 chained
  decode steps).
- Gotchas: `DynamicCache()` needs `config=` to pre-create the 18 layer
  objects (mixed DynamicSlidingWindowLayer/DynamicLayer for gemma3);
  returning a DynamicCache from torch.export fails ("no reconstruction for
  UserDefinedObjectVariable") -- return flat tensors instead; sliding-window
  layers expect 4-D per-layer k/v (stacking layers on dim0 then slicing
  `k[i]` gives 3-D and crashes the sliding update -- pass per-layer or keep
  the [NL,1,S,D] stack and index inside the wrapper, which works).
- aot.export of this decode wrapper SUCCEEDED (6952-line MLIR, ~34 s).

### Externalizing weights to stream.parameter.named (the repo contract)

- Plain `aot.export(nn.Module)` inlines ALL weights as dense_resource
  constants (vmfb 1.7 GB; 0 stream.parameter.named).
- `externalize_module_parameters(m)` alone does NOT change the simple export
  path (still 0 named params).
- The advanced API works: `class M(aot.CompiledModule)` with
  `params = export_parameters(m, external=True, external_scope="")` emits
  `#flow.parameter.named<"..."::"HF.name">` (IrGlobalTensor) -- verified the
  plumbing produces named params. BUT the procedural emitter (IREE) has only
  ~7 ops (tensor_dim/tensor_empty/...); rewriting the full gemma3 forward
  procedurally is a large job. The realistic path is: torch.export the
  wrapper -> hand/patch the MLIR to reference #flow.parameter.named, or
  wait for turbine's ExportedProgram import to handle it.
- iree-compile has NO flag to auto-externalize inline constants
  (checked --help; only executable substitution). IREE pass
  `iree-flow-outline-constants` outlines flow.tensor.constant that are
  ALREADY #flow.parameter.named.
- ParameterArchiveBuilder.add_module(m) + save() writes a real .irpa (1.66 GB
  for functiongemma f32) whose keys are the HF names -- matches what the
  runtime's params.cpp expects.

### Artifact build + benchmark spike COMPLETED (2026-12-30, functiongemma)

`tests/spike/build_fg_artifact.py` now produces a full artifact set in
`models/functiongemma-270m-it/` (gitignored): model.vmfb (1.66 GiB, inline
weights), model.irpa (1.66 GiB, ParameterArchiveBuilder, HF names),
vocab.gguf (262144 tokens), llama_iree.json (written directly -- gemma3_text
is not in SUPPORTED_ARCHITECTURES and n_kv*head_dim != hidden fails the
contract check; proper fix = schema+meta.py+config.cpp together per 4.8).
Key turbine facts learned:
- Multi-entrypoint: `aot.export` takes ONE function_name. Use
  `iree.turbine.aot.fx_programs.FxProgramsBuilder`: decorate two
  `export_program(args=..., name=...)` functions over one root module, then
  `aot.export(fxb)` -> one MLIR with both functions and ONE shared weight
  copy. Do NOT try to merge two separately-exported MLIRs: each carries its
  own `{-# dialect_resources ... #-}` blob and merged
  stream.tensor.constant ops fail lowering ("illegal for this phase").
- transformers 4.57.3 does NOT apply `embed_scale` in
  Gemma3TextScaledWordEmbedding.forward (scaling is baked into the stored
  weights; std 0.04 not 0.02). Multiplying by embed_scale breaks everything.
- Mask creation (masking_utils) is not vmap-traceable; pass an explicit 4-D
  bool causal mask (`torch.ones(1,1,s,s).tril()`) to bypass it. Bool masks
  are additive 0/-inf semantics -- using float-min instead corrupts softmax.
- iree-link takes ONE positional + repeated --link-module; but with inline
  weights a single combined trace is simpler and faster.
- safetensors bf16 tensors: `t.dtype` lookup dicts can miss (use
  str(dtype) fallback).
- Verification: iree-run-module prefill_bs1 vs eager maxdiff 3.3e-4, same
  argmax; decode_bs1 runs. `iree.runtime.load_vm_flatbuffer_file(path,
  driver="local-task")` works in-process for benchmarking (drivers:
  cuda/hip/local-sync/local-task/vulkan; NOT "local").
- `tests/spike/bench_fg_iree_inproc.py`: pp128 ~8.7 t/s, tg1 ~9.9 t/s
  (tg1 = full single-token forward, no KV cache in this spike ABI).
- `build/bin/llama-bench` CANNOT run these artifacts: upstream binary is
  ggml/GGUF-only ("invalid magic characters ... expected 'GGUF'"), no
  --iree-* flags (fork_check.py exit 1). Benchmark numbers come from the
  in-process IREE driver, clearly labeled as NOT llama-bench.

## llama-bench fork flags landed; dispatch SEGV in our Session (2026-12-31)

The fork patches ARE in the working tree now (uncommitted):
`third_party/llama.cpp` has `--iree-config/--iree-module/--iree-weights/
--iree-device/--iree-max-ctx` in llama-bench (fork_check.py rc 0), and
`build/bin/llama-bench` builds and loads the artifact set. But the first
`iree_vm_invoke` SEGVs inside a JIT'd kernel (local-task worker thread,
frame `iree_hal_cmd_execute_dispatch_tiles`), so llama-bench itself cannot
report numbers yet. Final measured fallback numbers:
`python tests/spike/bench_fg_iree_inproc.py -p 128 -d 64 -r 5` →
pp128 **8.58 t/s**, tg1 **15.88 t/s** (decode_bs1 = full single-token
forward, no KV cache; tg is compute-bound so it looks high vs a KV-cache
decode).

SEGV status (signature stable across runs):
- READ fault at registers holding two packed i32s (low half 640/642/643 =
  hidden_dim; high half garbage) = bad 64-bit index arithmetic in the
  compiled kernel; ASan-reproducible; both local-task and local-sync;
  happens through the pure C API (llama_iree_init + llama_iree_eval) with
  NO llama.cpp involved.
- The SAME artifacts run fine through: `iree-run-module` and
  `tests/spike/tooling_driver.c` (iree_tooling_* path, mmap module load,
  parse_variants inputs). Tiny model (zero-dispatch) runs fine through our
  Session. So: module+runtime+weights good; bug is 100% in Session/Eval.
- Eliminated: input construction (manual DEVICE_LOCAL+SCOPED-map views
  through the tooling context = ok), NULL proactor pool (device create
  asserts pool — pool required), mmap-vs-preload module load (tried
  iree_io_file_contents_read; still SEGV), allocator/channel/profiling
  flag differences (no-ops without flags). Untried deltas: tooling's
  allocator_select device policy vs ours, device group builder vs
  create_from_device (read identical). NOT root-caused — needs deeper
  binding-fixup investigation (block_processor.c).
- Experiment-design lessons from the elimination sweep (keep applying):
  * A known-good reference path (tooling/iree-run-module) is the fastest
    bisection baseline: diff Session vs tooling and test ONE delta at a
    time. Sweeping several deltas in one context creation makes results
    unreadable.
  * Before testing a hypothesis, verify the hypothesis's own premises
    (the NULL-proactor experiment was invalid: device creation asserts a
    non-null pool).
  * When a candidate delta is eliminated, restore the config immediately —
    TEMP changes compound and pollute the next experiment.
- `tests/spike/tooling_driver.c` = `tooling-driver` target: the known-good
  reference driver (kept). `tests/spike/tiny_probe.c` was removed.

## Current user authorization (2027-01-02)

The user's earlier "No — stop here" applied ONLY to the iree-convert-parameters
examination turn. Since then the user has explicitly directed: commit changes,
initialize git LFS, and most recently "run the export" (re-run
scripts/export-model.py on functiongemma-270m-it to regenerate cpu-new/ with
vocab.gguf). These later directives supersede the old stop. Do not treat the
examination refusal as blocking model export work.

## scripts/export-model.py (turbine vmfb + native-dtype irpa)

`scripts/export-model.py <model-dir> <out-dir> [--target llvm-cpu]`:
- vmfb: iree-turbine FxProgramsBuilder trace (prefill_bs1/decode_bs1),
  weights externalized via `externalize_module_parameters` BEFORE tracing +
  `_strip_param_scope` (empty scope for the runtime provider). Traced in the
  source weights' NATIVE dtype (read from the safetensors header, NOT config
  torch_dtype -- the latter is often absent/wrong). Code-only (~0.3 MiB).
- irpa: `iree-create-parameters` builds the skeleton (one --data decl per
  param, native dtype/shape); real bytes are then filled into the storage
  segment and verified bit-exact vs the source. Target-independent (byte-
  identical across llvm-cpu/vmvx). The tool CANNOT ingest real bytes (only
  zeroed/splat; @file is an upstream TODO) -- skeleton+fill is the honest
  interpretation, documented in the script docstring.
- Tied models: archive holds only source tensors; runtime aliases
  lm_head.weight -> model.embed_tokens.weight at load
  (params.cpp alias_tied_embeddings, called from session.cpp before
  check_names). Verified e2e on functiongemma: 511 MiB bf16 irpa + 0.30 MiB
  vmfb, eval prefill+decode rc=0.
- GOTCHA: bytes(untyped_storage()) on a large mmap'd safetensors tensor is
  pathologically slow (minutes for 335 MB); view through int16 + numpy
  instead (linear). Graph dtype MUST equal archive dtype (provider binds
  byte-exact) -- bf16 archive needs bf16 graph.
- Fixture: tests/fixtures/tiny-llama-hf/ (random bf16 tied weights, config
  torch_dtype=bfloat16) for e2e export tests.

## iree-convert-parameters vs canonical irpa (examined 2027-01)

`iree-convert-parameters --parameters=model.safetensors --output=x.irpa`
works (536 MB / 3 s) but is NOT a drop-in for the canonical irpa:
- dtype: output keeps safetensors native BF16; canonical (turbine-built)
  is f32 and the vmfb dispatches are all f32. Binding bf16 params into
  f32 consumers was NOT numerically verified (check paused).
- entries: 236 vs 237 — the converter does not materialize the tied
  `lm_head.weight`; the vmfb references it and init fails with
  `NOT_FOUND ... io_parameters.load` (runtime parses config `tied` but
  never aliases). Fix options: tied alias in export, or runtime alias on
  `tied_embeddings` when the archive lacks lm_head.
- canonical irpa metadata blobs are turbine `PYTORCH:{"type": "Tensor"...}`
  JSON, not params.py `dtype:shape` — export/params.py read_irpa cannot
  parse the spike-built canonical archive (runtime C parser is fine).
- `iree-create-parameters` only makes zero/splat archives (@file syntax
  is a TODO upstream); no supported way to duplicate an entry except a
  2nd safetensors input + `--rename`.

## Git state

- Initial scaffold commit: 59459e8 (master). No user.name/user.email
  configured; commits used `-c` fallback identity.
- `.gitmodules` points third_party/llama.cpp at placeholder
  `https://github.com/your-org/llama.cpp`; the local checkout's origin is
  `sphaiphi/llama.cpp` @ d01252fb5 (upstream master, no iree patches).
- A stale `.git/index.lock` (zero bytes, root-owned) blocked `git add` once;
  removed after confirming no git process was running.