# Adding a model family

Checklist (AGENTS.md section 5). Everything below lives in `export/` except
the tiny fixture and the e2e test.

## 1. Step wrapper

Create `export/llama_iree_export/models/<family>.py`:

- Reuse the transformers submodules (attention, MLP, norm) instead of
  re-implementing them.
- Take the KV cache as **explicit tensor arguments** — no in-module cache
  state. The runtime owns paging (`runtime/src/kv_pages.cpp`).
- Implement `forward_torch(...)` (pure torch, used by the logits reference)
  and the IREE trace that emits the same graph.
- Register the family in `models/__init__.py` (`FAMILIES` mapping) and make
  `model_type` in the artifact match.

## 2. Exported functions

Export the standard signatures, identical to Llama:

- `prefill_bsN(input_ids[1,n], pos[1,n], k_pages..., v_pages..., out logits[1,n_vocab])`
- `decode_bsN(input_ids[bs,1], pos[bs,1], k_pages..., v_pages..., out logits[bs,n_vocab])`

for every bucket in `batch.prefill` / `batch.decode`.

## 3. Fixture + e2e test

- Add `tests/fixtures/tiny-<family>/config.json` (tiny random config, same
  shape as `tests/fixtures/tiny-llama/config.json`).
- Add an e2e logits test comparing IREE output against `forward_torch`
  (tolerance only on logits — AGENTS.md hard rule 9). Token IDs must match HF
  exactly; never loosen those comparisons.

## 4. Parameter names

Every `#stream.parameter.named` in the emitted MLIR must exist in the IRPA:

```bash
cmake --build build --target iree-run-module
./build/iree/tools/iree-run-module --module=model.vmfb --device=local-task \
  --parameters=model=model.irpa --function=decode_bs1 --input=...
```

`export/llama_iree_export/verify/names.py` runs this check automatically at
the end of `build`.

## 5. Gotchas that bite

- Tied embeddings: export skips `lm_head.weight` when
  `tie_word_embeddings` is true; `params.rename_tied_lm_head` handles the
  naming.
- `n_vocab` can exceed the tokenizer size — pad logits handling per
  `docs/artifact-contract.md` (vocab section).
- ggml tensor dims are innermost-first (`ne[0]`), MLIR shapes are
  outermost-first; convert once, in the fork boundary, never twice.
- RoPE: precomputed cos/sin tables are exported as parameters; do not rotate
  inside the graph (blocks context-shift support later).

## 6. Before finishing

- [ ] `python -m pytest -q tests/export`
- [ ] `ctest --test-dir build -L e2e --output-on-failure`
- [ ] Fusion check passes if the family uses quantized weights
      (`--compile-to=flow`).
- [ ] README family table + this doc updated.