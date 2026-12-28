# Artifact contract

Every exported model directory contains exactly four artifacts plus the
contract file:

| File | Content |
|---|---|
| `model.vmfb` | Compiled IREE module (flatbuffer). Functions `prefill_bsN` / `decode_bsN` for every exported bucket. |
| `model.irpa` | IREE parameter index over the raw weight bytes. |
| `vocab.gguf` | GGUF vocab/metadata for llama.cpp's tokenizer. |
| `llama_iree.json` | The contract: geometry, batch tables, quant format, versions. |
| `chat_template.jinja` | (optional) Chat template, copied from HF config when present. |

`llama_iree.json` is validated by three consumers that must stay in sync
(AGENTS.md hard rule 8):

1. `schemas/llama_iree.schema.json` — JSON Schema, the normative field list.
2. `export/llama_iree_export/meta.py` — writer + `validate_meta()`.
3. `runtime/src/config.cpp` — loader + runtime checks.

A change to any field touches all three in one PR. Breaking changes bump
`schema_version` (currently `1`, pinned in `deps.lock`); the runtime refuses
artifacts whose `schema_version != LLAMA_IREE_SCHEMA_VERSION`.

## Field reference

```jsonc
{
  "schema_version": 1,              // contract version; must match runtime
  "model_type": "llama",            // family key; selects the Step wrapper
  "n_layer": 32, "n_head": 32, "n_head_kv": 8,
  "n_embd": 4096,                   // hidden size; head_dim = n_embd / n_head
  "n_vocab": 128256,                // logit width; may exceed tokenizer size
  "max_ctx": 8192,
  "rope": { "theta": 500000.0, "factor": 1.0 },
  "kv": {
    "type": "f16",                  // f32 | f16 | bf16 | q8_0 (reserved)
    "head_dim": 128                 // must equal n_embd / n_head
  },
  "batch": {
    "prefill": [1, 2, 4, 8, ...],   // exported prefill buckets, ascending
    "decode":  [1, 2, 4, 8, ...]    // exported decode buckets, ascending
  },
  "quant": {                        // absent = unquantized weights
    "format": "qlinear4",
    "group_size": 128,
    "bits": 4,
    "symmetric": true
    // act_order / desc_act are REJECTED, never silently ignored
  },
  "compiler": {
    "iree_version": "3.15.0rc20261212",  // must equal deps.lock / runtime
    "target": "llvm-cpu",
    "compile_to": "vm"              // or "flow" for fusion checks
  },
  "export": {
    "tool_version": "...", "hf_revision": "...", "timestamp": "..."
  }
}
```

## Validation rules (runtime, `config.cpp`)

- `schema_version` equals the compiled-in `LLAMA_IREE_SCHEMA_VERSION`.
- `compiler.iree_version` equals `LLAMA_IREE_IREE_RELEASE` (one IREE version,
  AGENTS.md hard rule 5). `LLAMA_IREE_STRICT_VERSIONS=OFF` downgrades the
  version mismatch to a warning only.
- `batch.prefill` and `batch.decode` are strictly ascending and contain >= 1.
- `n_embd % n_head == 0`, `n_head % n_head_kv == 0`,
  `kv.head_dim == n_embd / n_head`.
- `quant.format` known; `quant.act_order == true` → hard error (GPTQ
  `desc_act` unsupported, docs/quantization.md).
- `model_type` has a registered family.

## Weights

- IREE loads raw bytes from the IRPA: the graph's element type must equal the
  file dtype (AGENTS.md gotcha). The exporter never re-encodes silently.
- Tied embeddings: `lm_head.weight` may be absent from the file; the runtime
  reuses `model.embed_tokens.weight` (export renames it via
  `params.rename_tied_lm_head`).
- Parameter names in the IRPA must match every `#stream.parameter.named`
  in the vmfb exactly; `verify/names.py` and `runtime/src/params.cpp` both
  enforce this (`check_names`).