# CLI options

Options added by the fork. All are registered in `common/arg.cpp` with env
aliases, mapped in `common_model_params_to_llama()` / context params, and
validated in the library (the IREE path in `llama-context.cpp`), not only in
the CLI (AGENTS.md section 5).

## llama-cli / llama-server: IREE backend

| Option | Env | Default | Meaning |
|---|---|---|---|
| `--iree` | `LLAMA_IREE` | off | Run the forward pass with IREE instead of ggml. |
| `--iree-device <uri>` | `LLAMA_ARG_IREE_DEVICE` | first available | IREE HAL device URI, e.g. `local-task`, `vulkan`, `rocm`, `cuda`. |
| `--iree-threads <n>` | `LLAMA_ARG_IREE_THREADS` | 0 = auto | Task async threads for the IREE device. |
| `--iree-hf-tokenizer` | `LLAMA_ARG_IREE_HF_TOKENIZER` | off | Use tokenizers-cpp for HF tokenizers instead of the GGUF vocab path. |
| `--iree-strict-versions` | `LLAMA_IREE_STRICT_VERSIONS` | on | Refuse artifacts whose `iree_version` / `schema_version` differ from the build. |

## Batching

| Option | Env | Default | Meaning |
|---|---|---|---|
| `--iree-prefill-max <n>` | `LLAMA_ARG_IREE_PREFILL_MAX` | largest bucket | Cap the prefill bucket used; prompts above it are chunked. |
| `--iree-decode-max <n>` | `LLAMA_ARG_IREE_DECODE_MAX` | largest bucket | Cap the decode bucket (batch size ceiling per IREE call). |
| `--iree-kv-pages <n>` | `LLAMA_ARG_IREE_KV_PAGES` | 64 | Page size (tokens) for the paged KV cache. |

## Server specifics

- `--cache-ram`, `--ctx-checkpoints` are **rejected** with the IREE backend
  until the state API and RoPE re-rotation exist (AGENTS.md section 9).
- Context shift / `seq_add`: unsupported; the server returns an error rather
  than faking correctness.
- All other server flags behave as upstream.

## Build-time (CMake)

| Option | Meaning |
|---|---|
| `LLAMA_IREE` | Build the IREE backend (master switch). |
| `LLAMA_IREE_TARGETS` | `cpu`, `vulkan`, `rocm`, `cuda`, `all` — which HAL drivers to embed. |
| `LLAMA_IREE_HF_TOKENIZER` | Build `src/hf_tokenizer.cpp` against tokenizers-cpp. |
| `LLAMA_IREE_BUILD_SERVER` | Build `llama-server`. |
| `LLAMA_IREE_BUILD_TESTS` | Register the ctest suites. |
| `LLAMA_IREE_BUILD_UPSTREAM_TESTS` | Also build/run upstream llama.cpp tests (no-IREE check). |
| `LLAMA_IREE_STRICT_VERSIONS` | Compile-time default for the runtime check. |

## Exporter CLI (`python -m llama_iree_export.cli`)

| Subcommand / flag | Meaning |
|---|---|
| `build --hf <id-or-path>` | Export an HF transformers model. |
| `build --tiny <dir>` | Export the tiny random model (tests; dir holds `config.json`). |
| `--target <t>` | IREE target: `llvm-cpu`, `vulkan`, `rocm`, `cuda`. |
| `--decode-bs 1,2,4` | Decode buckets to export. |
| `--prefill-bs 1,2,...` | Prefill buckets (default derived from decode list). |
| `--compile-to flow` | Stop at Flow IR for the dequant+matmul fusion check. |
| `--out <dir>` | Artifact directory. |