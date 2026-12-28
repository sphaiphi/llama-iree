# Quantization

## The standard layout: `QLinear4`

All int4 formats are converted at export time to one layout the compiled
graph understands (AGENTS.md section 5):

| Tensor | dtype | Shape | Meaning |
|---|---|---|---|
| `qweight` | uint8 | `[out, in/2]` | Two 4-bit values per byte. **Low nibble = even input column**, high nibble = odd column. |
| `scales` | graph dtype (f16/bf16/f32) | `[out, in/group_size]` | Per-group scale. |
| `zeros` | uint8 | `[out, in/group_size]` | Per-group zero point (stored as `quantized_zero`, see per-format notes). |

Dequantization in the graph: `(q - zero) * scale`, fused with the matmul in
one dispatch (checked with `--compile-to=flow`, AGENTS.md section 5.3).

Converters live in `export/llama_iree_export/quant/`. Every converter:

1. refuses unsupported variants with `NotImplementedError` (never silently
   approximate — AGENTS.md hard rule 9 / section 5.4),
2. has a pytest comparing dequantization against the source library's own
   dequant, **bit-exact**.

## Per-format rules

### compressed-tensors (llm-compressor)

- int4 values are stored with a **+8 offset**; subtract it before unpacking.
- Only `pack-quantized` + `group_size` + symmetric per-group is supported;
  asymmetric, per-channel, and 8-bit variants raise `NotImplementedError`.

### GPTQ

- `qzeros` store `zero - 1`; add 1 back.
- `desc_act=True` is **rejected** (`NotImplementedError` at export;
  `config.cpp` also rejects `quant.act_order` in artifacts).
- `group_size=128` with `bits=4` only for now.

### AWQ

- Columns are packed in the order `[0,2,4,6,1,3,5,7]`; undo with
  `[0,4,1,5,2,6,3,7]` (`quant/qlinear4.py: AWQ_UNPERMUTE`).
- scales are per-group f16; zeros are usually absent (symmetric) — treat as
  zero point 0 in that case.

### FP8

- AMD MI300 uses FNUZ; llm-compressor writes OCP `e4m3fn`. **Re-encode, do
  not reinterpret** (AGENTS.md gotcha).

## Adding a format

1. `export/llama_iree_export/quant/<format>.py` with
   `convert(state_dict, cfg) -> dict[str, Tensor]` producing the layout above.
2. `tests/export/test_quant_<format>.py`: bit-exact comparison against the
   library's dequant (e.g. `compressed_tensors`, `gptqmodel`, `autoawq`).
3. Register in `quant/__init__.py` and in `meta.py`'s allowed `quant.format`
   list (+ schema).
4. Run the fusion check; a dispatch count that grew means dequant escaped the
   matmul fusion — investigate before shipping.