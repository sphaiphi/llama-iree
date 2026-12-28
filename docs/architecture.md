# llama-iree architecture

## Overview

llama-iree replaces the ggml backend of llama.cpp with [IREE](https://iree.dev)
for the model forward pass. llama.cpp keeps everything around the model:
tokenization, sampling, grammars, the OpenAI-compatible server. IREE runs the
compiled model graph (`model.vmfb`) with weights loaded from `model.irpa`.

```
                llama.cpp (fork, branch iree/main)
  tokenizer  sampling  grammar  llama-server  llama-context
                                                    |
                                    llama-iree.h (stable C ABI)
                                                    |
                      runtime/ (libllama-iree, pure C++)
        config   params(IRPA)   session(IREE)   kv_pages   batch_split
                                                    |
                                   IREE runtime (third_party/iree)
                                                    |
                          model.vmfb + model.irpa (export/ output)
```

## Components

### The fork (`third_party/llama.cpp`, branch `iree/main`)

A small diff against upstream, always wrapped in `#ifdef LLAMA_USE_IREE` or
`# --- llama-iree patch: begin/end ---` blocks. The fork never includes IREE
headers; it only sees `runtime/include/llama-iree.h`. New CLI options live in
`common/` and map into `llama_model_params` / `llama_context_params`
(`iree_*` fields exist in every build, no `#ifdef` in `llama.h`).

### The runtime (`runtime/`, target `libllama-iree`)

| File | Role |
|---|---|
| `include/llama-iree.h` | The only public surface. Stable C ABI, `LLAMA_IREE_ABI_VERSION`. Append-only struct evolution. |
| `src/config.cpp` | Parses `llama_iree.json`; validates schema version, IREE release, batch-size tables, head/KV geometry. Rejects unsupported quant flags (GPTQ `desc_act`). |
| `src/params.cpp` | Loads `model.irpa` (IREE parameter index) or a safetensors folder; checks that every `#stream.parameter.named` in the module exists in the index. |
| `src/session.cpp` | One IREE VM instance/context per `llama_context`; driver/device selection; function lookup (`prefill_bsN`, `decode_bsN`). |
| `src/kv_pages.cpp` | Page-table KV cache: sequences own fixed-size page runs; add/remove/copy without moving live data. No IREE dependency. |
| `src/batch_split.cpp` | Splits a mixed llama-server batch into IREE-sized calls (bucket padding to `prefill_bsN` / `decode_bsN`), then restores logits in original batch order. No IREE dependency. |
| `src/eval.cpp` | Builds VM argument lists, pushes KV page buffers, invokes the module, reads logits back. |
| `src/iree_api.cpp` | C ABI implementation on top of the C++ classes. Never throws across the boundary; IREE status becomes an error string. |
| `src/hf_tokenizer.cpp` | Optional wrapper around tokenizers-cpp for HF tokenizers (`LLAMA_IREE_HF_TOKENIZER=ON`). |

Threading rule: one IREE session per `llama_context`, called only from the
decode thread. The fork hands whole batches over; the runtime does the
splitting internally.

### The exporter (`export/`, python package `llama_iree_export`)

- `models/` — per-family `Step` wrappers (HF transformers submodules with
  explicit KV tensors). Currently: llama + a tiny random model used by tests.
- `compile.py` — HF → MLIR (`iree.compiler`) → `model.vmfb`; `--compile-to=flow`
  exposes intermediate IR for the fusion check.
- `params.py` — writes `model.irpa` (parameter index over raw weight bytes).
  Graph dtype must equal file dtype: IREE loads raw bytes, no conversion.
- `vocab.py` — writes `vocab.gguf` (tokenizer metadata for llama.cpp), padding
  `n_vocab` beyond the tokenizer size with `[PADn]`/UNUSED ids.
- `quant/` — converters to the standard `QLinear4` layout (see
  `docs/quantization.md`). Unsupported variants raise `NotImplementedError`;
  nothing is approximated silently.
- `meta.py` — artifact contract. Any field change touches
  `schemas/llama_iree.schema.json`, `meta.py`, and `runtime/src/config.cpp`
  together, and bumps `schema_version` on breaking changes.

## Data flow at inference

1. `llama-server` batches sequences; `llama-context` calls the runtime with a
   `llama_iree_batch_t` (mixed prefill + decode rows).
2. `batch_split` groups rows into calls matching exported batch sizes; prompts
   longer than a bucket are chunked.
3. `kv_pages` maps each sequence's tokens to physical pages; the runtime passes
   page buffers to the module, so no KV data is copied between calls.
4. `eval` invokes `prefill_bsN` / `decode_bsN`; logits are gathered back into
   batch order and handed to llama.cpp's sampler.

## Unsupported on purpose (for now)

- `seq_add` / context shift: the fork returns an error instead of faking it.
- `--cache-ram`, `--ctx-checkpoints`: need the state API and RoPE re-rotation.
- GPTQ `desc_act=True`: rejected at export time and at config load.