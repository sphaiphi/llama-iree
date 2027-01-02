# llama-iree

Run LLMs in **llama.cpp** with **IREE** as the inference engine.

llama.cpp keeps doing what it's good at: tokenizer, sampling, grammar, chat templates,
and the OpenAI-compatible `llama-server`. IREE replaces the forward pass with a model
compiled ahead of time from MLIR (Hugging Face transformers → MLIR → `.vmfb`), using
weights from (quantized) safetensors packed into a single `.irpa` file.

> **Status: experimental.** APIs, the artifact format and CLI options may change without
> notice. Supported today: Llama-family models, CPU (`llvm-cpu`). Vulkan/ROCm are in
> progress. See [Limitations](#limitations).

---

## How it works

```
             ┌──────────────────────── llama-server / llama-cli ────────────────────────┐
 request ──▶ │ tokenizer (vocab.gguf) → slots/batching → llama_decode → sampling/grammar│ ──▶ text
             └───────────────────────────────────┬──────────────────────────────────────┘
                                                 │ llama_iree_eval (C ABI)
                                   ┌─────────────▼─────────────┐
                                   │ libllama-iree (runtime/)  │  page table, batch split,
                                   │  IREE runtime + HAL       │  prefill_bsN / decode_bsN
                                   └─────────────┬─────────────┘
                                   model.vmfb  +  model.irpa  (+ llama_iree.json)
```

| Part | Source | Notes |
|---|---|---|
| Model graph | HF transformers → iree-turbine → MLIR → `model.vmfb` | Compiled once per architecture and target; code only — weight globals are externalized and bound from the `.irpa` at load |
| Weights | safetensors (native bf16/fp16/f32, or W4A16 from llm-compressor / GPTQ / AWQ) → `model.irpa` | One archive per model, independent of the compile target; tied `lm_head.weight` is aliased to the embedding at load |
| Tokenizer | `vocab.gguf` (vocab-only) | Optional fallback: HF `tokenizers` via tokenizers-cpp |
| Serving | llama.cpp (`llama-server`) | Unchanged API |

## Repository layout

```
llama-iree/
├── CMakeLists.txt  CMakePresets.json  deps.lock
├── third_party/
│   ├── llama.cpp/        # fork, branch iree/main (small hooks only)
│   ├── iree/             # pinned IREE release (runtime only)
│   └── tokenizers-cpp/   # optional
├── runtime/              # libllama-iree: all IREE C++ code behind include/llama-iree.h
├── export/               # Python package llama_iree_export: HF → vmfb + irpa + json
├── schemas/              # llama_iree.schema.json (artifact contract)
├── tests/                # unit, tokenizer, export, e2e
├── scripts/              # bootstrap.sh, build-model.sh, export-model.py,
│                         # sync-upstream.sh, bench.sh, make-tiny-fixture.py
├── models/               # exported artifacts (Git LFS-tracked)
├── docker/  docs/  .github/workflows/
```

## Requirements

| Tool | Version |
|---|---|
| CMake | ≥ 3.21 |
| Ninja | recommended |
| C/C++ compiler | GCC ≥ 11, Clang ≥ 14, or MSVC 2022 |
| Python | 3.10–3.12 (for export and tests) |
| Rust / cargo | only with `LLAMA_IREE_HF_TOKENIZER=ON` |
| GPU SDK | Vulkan SDK, ROCm or CUDA only for those targets |

The IREE compiler (`iree-base-compiler`) and runtime **must be the same release**.
Both are pinned in `deps.lock`.

## Quick start

1. **Clone with submodules**
   ```bash
   git clone --recursive https://github.com/your-org/llama-iree
   cd llama-iree
   git lfs install --local   # model artifacts under models/ are LFS-tracked
   ```
2. **Set up Python**
   ```bash
   python -m venv .venv && . .venv/bin/activate
   pip install -e export/ pytest
   ```
   > The `iree-base-compiler` pin in `export/pyproject.toml` tracks a release
   > candidate from `deps.lock`. If that exact version is not on PyPI yet,
   > install without dependency resolution and add the rest by hand:
   > `pip install --no-deps -e export/ && pip install pytest numpy safetensors
   > transformers iree-base-compiler==<deps.lock version>`.
3. **Build (CPU)**
   ```bash
   cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
   cmake --build build -j
   ```
4. **Build a model** from a Hugging Face folder
   ```bash
   scripts/build-model.sh --hf ./llama32-1b-w4a16 --target llvm-cpu --out models/llama32-1b
   ```
   Or with the turbine-based exporter (weights stay in their native dtype,
   e.g. bf16 — no f32 upcast — and the archive is independent of the target):
   ```bash
   scripts/export-model.py ./llama32-1b-w4a16 models/llama32-1b --target llvm-cpu
   ```
   Both emit the same artifact contract:
   ```
   models/llama32-1b/
   ├── model.vmfb        # compiled graph (code only, weights externalized)
   ├── model.irpa        # weights (native dtype, target-independent)
   ├── vocab.gguf        # tokenizer + chat template
   └── llama_iree.json   # artifact contract
   ```
   > Model binaries under `models/` are tracked with Git LFS (see
   > `.gitattributes`); `git lfs install --local` once after cloning.
5. **Chat in the terminal**
   ```bash
   ./build/bin/llama-cli -m models/llama32-1b/vocab.gguf \
     --iree-module  models/llama32-1b/model.vmfb \
     --iree-weights models/llama32-1b/model.irpa \
     --iree-config  models/llama32-1b/llama_iree.json \
     --iree-device  local-task --jinja
   ```
6. **Serve**
   ```bash
   ./build/bin/llama-server -m models/llama32-1b/vocab.gguf \
     --iree-module  models/llama32-1b/model.vmfb \
     --iree-weights models/llama32-1b/model.irpa \
     --iree-config  models/llama32-1b/llama_iree.json \
     --iree-device  local-task -c 8192 -np 4 -t 8 --jinja --port 8080
   ```
   ```bash
   curl http://localhost:8080/v1/chat/completions -H "Content-Type: application/json" \
     -d '{"messages":[{"role":"user","content":"Explain MLIR in one sentence."}]}'
   ```

## Build options

| CMake option | Default | Purpose |
|---|---|---|
| `LLAMA_IREE` | `ON` | Build the IREE inference path |
| `LLAMA_IREE_TARGETS` | `cpu` | Any of `cpu;vulkan;rocm;cuda;metal` |
| `LLAMA_IREE_HF_TOKENIZER` | `OFF` | HF tokenizer fallback (needs cargo) |
| `LLAMA_IREE_BUILD_SERVER` | `ON` | Build `llama-server` |
| `LLAMA_IREE_BUILD_TESTS` | `ON` | Superproject tests |
| `LLAMA_IREE_BUILD_UPSTREAM_TESTS` | `OFF` | llama.cpp's own tests |
| `LLAMA_IREE_STRICT_VERSIONS` | `OFF` | Fail if submodules differ from `deps.lock` |

GPU example:
```bash
cmake -B build-vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_IREE_TARGETS="cpu;vulkan"
```

## CLI options added by this project

> **These flags only exist in the llama.cpp fork** (`third_party/llama.cpp`,
> branch `iree/main`). A plain upstream `llama-cli` / `llama-server` rejects
> `--iree-*` with "invalid argument"; the e2e tests skip themselves on such
> builds until the fork patches are applied.

| Option | Env var | Purpose |
|---|---|---|
| `--iree-module FNAME` | `LLAMA_ARG_IREE_MODULE` | Compiled `.vmfb`. Setting it enables the IREE path |
| `--iree-weights PATH` | `LLAMA_ARG_IREE_WEIGHTS` | `.irpa` file or safetensors folder |
| `--iree-config FNAME` | `LLAMA_ARG_IREE_CONFIG` | `llama_iree.json` |
| `--iree-device NAME` | `LLAMA_ARG_IREE_DEVICE` | `local-task` (default), `vulkan`, `hip`, `cuda`, … |
| `--iree-list-devices` | none | Print available IREE devices and exit |
| `--iree-flag KEY=VAL` | `LLAMA_ARG_IREE_FLAGS` | Pass a flag to the IREE runtime (repeatable) |

How existing options behave in IREE mode:

| Option | Behaviour |
|---|---|
| `-m` | Points to `vocab.gguf`; loaded as vocab-only |
| `-c` | Sizes the KV page pool. Per-sequence length must be ≤ `max_ctx` |
| `-np` | Must be ≤ the largest exported `decode_bs` |
| `-t` | Worker threads for `local-task` |
| Sampling, `--grammar`, `--json-schema`, `--jinja` | Unchanged |
| `--cache-ram`, `--ctx-checkpoints`, `--cache-reuse` | Forced to 0 |
| `--context-shift`, `--slot-save-path`, `--lora`, `--embedding`, `--mmproj`, speculative decoding, RoPE overrides | Rejected with an error |
| `-ngl`, `-sm`, `-ts`, `-dev`, `-fa` | Ignored with a warning |

Full details: [docs/cli-options.md](docs/cli-options.md).

## Supported models and quantization

| Architecture | Status |
|---|---|
| Llama 2 / 3 / 3.1 / 3.2 | Supported |
| Mistral, Qwen2 / 2.5 | Planned (shares the Llama wrapper) |
| Gemma, Phi, MoE models | Not yet (need their own wrapper) |

| Weight format | Status |
|---|---|
| bf16 / fp16 safetensors | Supported |
| llm-compressor W4A16 (`pack-quantized`, symmetric) | Supported |
| GPTQ (no act-order), AWQ | Planned |
| W8A16 | Planned |
| W8A8 int8, FP8 | Depends on the target hardware |
| GPTQ `desc_act=True`, NVFP4, bitsandbytes | Not supported |

Adding a model: [docs/adding-a-model.md](docs/adding-a-model.md).
Quantization details: [docs/quantization.md](docs/quantization.md).

## Testing

```bash
ctest --test-dir build -L unit      --output-on-failure   # runtime, no model needed
ctest --test-dir build -L export    --output-on-failure   # converter + QLinear4 (pytest)
ctest --test-dir build -L e2e       --output-on-failure   # tiny random model, CPU

# tokenizer vs Hugging Face (set the reference folder at configure time)
cmake -B build -DLLAMA_IREE_TOK_HF_DIR=$PWD/models/llama32-1b-hf
ctest --test-dir build -L tokenizer --output-on-failure

# fork still builds without IREE
cmake -B build-noiree -G Ninja -DLLAMA_IREE=OFF -DLLAMA_IREE_BUILD_UPSTREAM_TESTS=ON
cmake --build build-noiree -j && ctest --test-dir build-noiree
```

Three upstream tests fail for environmental reasons only (missing Git LFS
vocabs, system numpy/torch): `test-tokenizers-ggml-vocabs`,
`test-conversion-fp8`, `test-kv-cache-scales`. Everything else must pass.

Benchmark against the native ggml backends:
```bash
scripts/bench.sh models/llama32-1b
```

## Limitations

- One `.vmfb` per architecture **and** per target. New model families need a wrapper.
- No context shift, LoRA, embeddings, multimodal, speculative decoding or partial offload.
- Prompt cache in RAM and slot save/restore are disabled until the state API is implemented.
- The KV cache dtype is fixed at compile time (`-ctk` / `-ctv` must match `kv_type`).
- First load of a large model takes time. Use `--warmup` (default) and mmap'd IRPA.
- `scripts/export-model.py` traces batch size 1 only (`prefill_bs1` / `decode_bs1`);
  larger decode buckets need the `build-model.sh` path or a re-export.

## Versioning

| Item | Rule |
|---|---|
| Superproject | Semver tags (`v0.3.0`) |
| llama.cpp fork | `iree/main` rebased on an upstream tag, tagged `iree-bXXXX-vN` |
| IREE | One release for compiler + runtime, pinned in `deps.lock` |
| Artifacts | `schema_version` + `compiler_version` in `llama_iree.json`; the runtime refuses a mismatch |

Upgrade procedures: [docs/upgrading.md](docs/upgrading.md).

## Contributing

1. Open an issue first for anything bigger than a bug fix.
2. Put new logic in `runtime/` or `export/`, not in the llama.cpp fork.
3. Run `unit`, `export` and `e2e` tests before opening a PR.
4. Never commit model files outside `models/` (`*.vmfb`, `*.irpa`, `*.gguf`,
   `*.safetensors`). Artifacts under `models/` are the exception: they go
   through Git LFS (`.gitattributes`).

AI coding agents: read [AGENTS.md](AGENTS.md) first.

## License

MIT for code in this repository. Third-party components keep their licenses:
llama.cpp (MIT), IREE (Apache-2.0 with LLVM exceptions), tokenizers-cpp (Apache-2.0).
See `LICENSE` and `NOTICE`. Model weights are subject to their own licenses.

