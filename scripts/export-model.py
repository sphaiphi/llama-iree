#!/usr/bin/env python3
"""export-model.py -- export a HF model for llama-iree (turbine + irpa).

Usage:
  scripts/export-model.py <model-dir> <out-dir> [--target llvm-cpu]

Produces in <out-dir>:
  model.vmfb   traced prefill_bs1/decode_bs1 via iree-turbine, compiled for
               --target. Weight globals are EXTERNALIZED (#flow.parameter.named
               refs): the module carries no weight bytes, so the vmfb is
               small and target-specific.
  model.irpa   parameter archive built by iree-create-parameters: one data
               entry per weight with the SOURCE's native dtype/shape
               (safetensors BF16 stays BF16 -- no f32 upcast). The archive
               depends only on the source weights, never on --target, so
               exporting for two targets yields byte-identical archives.
               Tied models keep only the source tensors; the runtime
               aliases lm_head.weight -> model.embed_tokens.weight at load
               time (runtime/src/params.cpp).

Deviation (documented, not faked): iree-create-parameters at the pinned IREE
version can only declare zeroed/patterned storage ("@file" ingestion is an
upstream TODO, see iree-create-parameters-main.c). The archive SKELETON
(names, native dtypes, shapes, entry order) is therefore produced by the tool
itself; the real weight bytes are then filled through IREE's own parameter
archive file format (iree_io_stream write path semantics: 64-byte-aligned
storage segment, segment-relative refs). Byte content is verified against the
source safetensors tensors before the script succeeds.

The runtime binds the archive through the io_parameters user module
(runtime/src/params.cpp); tied lm_head.weight is aliased to embed_tokens at
load time when llama_iree.json says "tied": true (runtime/src/session.cpp),
so a native 236-entry archive is sufficient for tied models.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent

# --- IRPA (IREE parameter archive v0) constants ----------------------------
# Layout follows third_party/iree/runtime/src/iree/schemas/parameter_archive.h
IRPA_MAGIC = 0x41505249          # "IRPA"
IRPA_VERSION_MAJOR = 0
IRPA_VERSION_MINOR = 0
IRPA_HEADER_PREFIX_SIZE = 32     # magic, version, header_size, next, flags
IRPA_HEADER_V0_SIZE = 88         # prefix + 7 x u64 segment descriptors
IRPA_DATA_ENTRY_SIZE = 76        # packed entry (padded to 80 in the table)
IRPA_ENTRY_ALIGNMENT = 16
IRPA_DATA_ALIGNMENT = 64
# iree_hal_element_type_t = (numerical_type << 24) | bit_count
# (third_party/iree/runtime/src/iree/hal/buffer_view.h). The skeleton only
# needs these for storage sizing; the fill/verify path is byte-exact.
_INT_S, _INT_U, _FLOAT, _BRAIN = 0x11, 0x12, 0x21, 0x22
ST_DTYPE_TO_IRPA = {             # torch dtype -> IRPA element type
    torch.float64: (_FLOAT << 24) | 64, torch.float32: (_FLOAT << 24) | 32,
    torch.float16: (_FLOAT << 24) | 16, torch.bfloat16: (_BRAIN << 24) | 16,
    torch.int64: (_INT_S << 24) | 64, torch.int32: (_INT_S << 24) | 32,
    torch.int16: (_INT_S << 24) | 16, torch.int8: (_INT_S << 24) | 8,
    torch.uint8: (_INT_U << 24) | 8,
}
IRPA_DTYPE_NAME = {              # torch dtype -> iree-create-parameters type
    torch.float64: "f64", torch.float32: "f32", torch.float16: "f16",
    torch.bfloat16: "bf16", torch.int64: "i64", torch.int32: "i32",
    torch.int16: "i16", torch.int8: "i8", torch.uint8: "u8",
}


def _align(offset: int, alignment: int) -> int:
    return (offset + alignment - 1) // alignment * alignment


def _tensor_bytes(t: torch.Tensor) -> bytes:
    """Raw bytes of |t| in its native dtype (numpy has no bf16).

    Views through int16/uint8 rather than untyped_storage(): safetensors
    mmaps its tensors, and bytes(untyped_storage()) on a large mmap'd
    tensor is pathologically slow (minutes for 335 MB); the numpy route
    copies in linear time.
    """
    if t.dtype == torch.bfloat16:
        t = t.view(torch.int16)
    elif t.dtype in (torch.uint8, torch.int8):
        pass
    else:
        return t.contiguous().view(-1).numpy().tobytes()
    return t.contiguous().view(-1).numpy().tobytes()


def fail(msg: str) -> "NoReturn":  # noqa: F821
    print(f"export-model: error: {msg}", file=sys.stderr)
    raise SystemExit(1)


# ---------------------------------------------------------------------------
# vmfb: iree-turbine trace + iree-compile, weights externalized
# ---------------------------------------------------------------------------

def _strip_param_scope(mlir_text: str) -> str:
    """Drops turbine's forced "model" scope from #flow.parameter.named attrs.

    libllama-iree registers its io_parameters provider under the empty scope
    (runtime/src/params.cpp), so the graph must reference parameters without
    a scope prefix: #flow.parameter.named<"X"> not <"model"::"X">.
    """
    return re.sub(r'#flow\.parameter\.named<"model"::"([^"]+)">',
                  r'#flow.parameter.named<"\1">', mlir_text)


def native_dtype(model_dir: Path) -> torch.dtype:
    """The dtype the source weights are actually stored in.

    The graph must consume parameters in this dtype: the runtime binds
    archive bytes byte-exact (iree_io_parameter_index_provider), so a
    native-BF16 archive needs a BF16 graph. Read from the safetensors
    header (authoritative); config torch_dtype is only a fallback and is
    frequently absent or wrong.
    """
    shards = sorted(model_dir.glob("*.safetensors"))
    if shards:
        import struct
        data = shards[0].read_bytes()[:8 + 1 << 20]  # header is small
        n = struct.unpack("<Q", data[:8])[0]
        hdr = json.loads(data[8:8 + n])
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            return {"BF16": torch.bfloat16, "F16": torch.float16,
                    "F32": torch.float32, "F64": torch.float64}.get(
                        v["dtype"], torch.float32)
    cfg_path = model_dir / "config.json"
    name = "float32"
    if cfg_path.exists():
        name = json.loads(cfg_path.read_text()).get("torch_dtype", "float32")
    dtype = getattr(torch, name, None)
    if dtype is None or not dtype.is_floating_point:
        dtype = torch.float32
    return dtype


def build_vocab(model_dir: Path, out_dir: Path, n_vocab: int) -> None:
    """vocab.gguf from the HF tokenizer (repo writer, export/vocab.py).

    Optional: skipped with a warning when the model dir has no
    tokenizer.json (e.g. weights-only fixture dirs).
    """
    sys.path.insert(0, str(REPO / "export"))
    from llama_iree_export.vocab import TokenizerData, write_vocab_gguf

    if not (model_dir / "tokenizer.json").is_file():
        print("export-model: warning: no tokenizer.json in "
              f"{model_dir}; skipping vocab.gguf", file=sys.stderr)
        return
    tok = TokenizerData.load(model_dir)
    written = write_vocab_gguf(out_dir / "vocab.gguf", tok, n_vocab)
    print(f"    vocab.gguf written ({written} tokens)", flush=True)


def build_config(model_dir: Path, out_dir: Path, target: str,
                 n_vocab: int, tied: bool,
                 params: list[tuple[str, torch.Tensor]]) -> None:
    """llama_iree.json via the repo's meta.build_config (validated).

    meta.build_config enforces the same contract the runtime checks
    (runtime/src/config.cpp + schemas/llama_iree.schema.json), so a
    config this writes is guaranteed schema-valid. compiler_version comes
    from iree-compile itself because the runtime refuses anything that is
    not exactly deps.lock iree_release.
    """
    sys.path.insert(0, str(REPO / "export"))
    from llama_iree_export.export import _compiler_version
    from llama_iree_export.meta import (ARTIFACT_NAME, ModelMeta,
                                        build_config)
    from llama_iree_export.meta import ParamMeta

    cfg = json.loads((model_dir / "config.json").read_text())
    n_heads = cfg.get("num_attention_heads", 1)
    n_kv = cfg.get("num_key_value_heads", n_heads)
    head_dim = cfg.get("head_dim") or (cfg["hidden_size"] // n_heads)
    model_meta = ModelMeta(
        name=model_dir.name,
        architecture=cfg.get("model_type", "llama"),
        n_layer=cfg["num_hidden_layers"],
        n_head=n_heads,
        n_kv_head=n_kv,
        head_dim=head_dim,
        hidden_dim=cfg["hidden_size"],
        intermediate_dim=cfg["intermediate_size"],
        n_vocab=n_vocab,
        rope_theta=cfg.get("rope_theta", 10000.0),
        rms_eps=cfg.get("rms_norm_eps", 1e-5),
    )
    # Param dtypes as the archive stores them (native, no upcast).
    dtype_names = {torch.float32: "f32", torch.float16: "f16",
                   torch.bfloat16: "bf16", torch.int8: "i8",
                   torch.uint8: "u8", torch.int16: "i16",
                   torch.int32: "i32", torch.int64: "i64"}
    param_meta = {}
    for name, t in params:
        dt = dtype_names.get(t.dtype)
        if dt is None:
            fail(f"unsupported dtype {t.dtype} for {name}")
        param_meta[name] = ParamMeta(dtype=dt, shape=list(t.shape))

    doc = build_config(
        model_meta,
        decode_bs=(1,), prefill_bs=(1,),
        max_ctx=cfg.get("max_position_embeddings", 4096),
        page_size=64, kv_type="f16",
        target=target, compiler_version=_compiler_version(),
        params=param_meta, tied=tied,
        vocab_file="vocab.gguf" if (model_dir / "tokenizer.json").is_file()
        else "",
    )
    doc["hf_name"] = model_dir.name
    (out_dir / ARTIFACT_NAME).write_text(json.dumps(doc, indent=2) + "\n")
    print(f"    {ARTIFACT_NAME} written "
          f"({len(param_meta)} params, arch {model_meta.architecture})",
          flush=True)


def build_vmfb(model_dir: Path, out_dir: Path, target: str,
               prompt_len: int) -> tuple[int, int]:
    """Traces + compiles the module. Returns (n_params, n_vocab)."""
    from transformers import AutoModelForCausalLM

    from iree.turbine import aot
    from iree.turbine.aot.fx_programs import FxProgramsBuilder
    from iree.turbine.aot.params import externalize_module_parameters

    dtype = native_dtype(model_dir)
    print("==> loading model", flush=True)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)
    model.eval()
    cfg = model.config
    print(f"    {time.time() - t0:.1f}s; vocab={cfg.vocab_size} "
          f"tied={bool(cfg.tie_word_embeddings)}", flush=True)

    # Externalize BEFORE tracing: every parameter becomes a
    # #flow.parameter.named global, so the vmfb carries no weight bytes.
    externalize_module_parameters(model)

    class Step(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, position_ids):
            s = input_ids.shape[1]
            # Explicit 4-D bool causal mask: transformers' masking_utils is
            # not vmap-traceable.
            am = torch.ones(1, 1, s, s, dtype=torch.bool).tril()
            out = self.m(input_ids=input_ids, position_ids=position_ids,
                         attention_mask=am, use_cache=False)
            return out.logits

    step = Step(model)
    ids = torch.ones(1, prompt_len, dtype=torch.int64)
    pos = torch.arange(prompt_len, dtype=torch.int64).view(1, prompt_len)
    ids1 = torch.ones(1, 1, dtype=torch.int64)
    pos1 = torch.ones(1, 1, dtype=torch.int64)

    fxb = FxProgramsBuilder(step)

    @fxb.export_program(args=(ids, pos), name="prefill_bs1")
    def prefill_fn(m, input_ids, position_ids):
        return m(input_ids, position_ids)

    @fxb.export_program(args=(ids1, pos1), name="decode_bs1")
    def decode_fn(m, input_ids, position_ids):
        return m(input_ids, position_ids)

    t0 = time.time()
    exp = aot.export(fxb)
    mlir_path = out_dir / "model.mlir"
    mlir_path.write_text(_strip_param_scope(str(exp.mlir_module)))
    print(f"    traced prefill_bs1+decode_bs1 in {time.time() - t0:.1f}s",
          flush=True)

    compiler = shutil.which("iree-compile")
    if compiler is None:
        fail("iree-compile not found (activate the export venv)")
    t0 = time.time()
    vmfb = out_dir / "model.vmfb"
    r = subprocess.run(
        [compiler, str(mlir_path), f"-o={vmfb}",
         "--iree-input-type=torch",
         f"--iree-hal-target-backends={target}"],
        capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-4000:], file=sys.stderr)
        fail(f"iree-compile failed (target {target})")
    mlir_path.unlink()
    print(f"    model.vmfb {vmfb.stat().st_size / 2**20:.2f} MiB "
          f"(target {target}) in {time.time() - t0:.1f}s", flush=True)

    # Sanity: weights must be externalized, not embedded. The vmfb must be
    # tiny (code only) and must reference the tied lm_head by name through
    # the io_parameters module.
    blob = vmfb.read_bytes()
    if len(blob) > 64 * 2**20:
        fail(f"vmfb is {len(blob) / 2**20:.0f} MiB -- weights look embedded; "
             "externalize_module_parameters did not take effect")
    if b"lm_head.weight" not in blob or b"io_parameters" not in blob:
        fail("vmfb has no externalized parameter references "
             "(lm_head.weight / io_parameters)")
    print("    vmfb is code-only (weights externalized)", flush=True)
    return len(model.state_dict()), cfg.vocab_size


# ---------------------------------------------------------------------------
# irpa: iree-create-parameters skeleton (native dtypes) + verified byte fill
# ---------------------------------------------------------------------------

def load_source_params(model_dir: Path) -> list[tuple[str, torch.Tensor]]:
    """Reads the model's safetensors shards, preserving native dtypes."""
    from safetensors import safe_open

    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        fail(f"no .safetensors files in {model_dir}")
    params: list[tuple[str, torch.Tensor]] = []
    for shard in shards:
        with safe_open(str(shard), framework="pt") as f:
            for name in f.keys():
                params.append((name, f.get_tensor(name)))
    return params


def build_irpa(model_dir: Path, out_dir: Path,
               params: list[tuple[str, torch.Tensor]], tied: bool) -> None:
    """model.irpa via iree-create-parameters, native dtypes, target-free.

    Step 1: declare every parameter with its source dtype/shape using
    iree-create-parameters -> archive skeleton with zeroed storage.
    Step 2: fill the storage segment with the real bytes through IREE's own
    archive layout and verify every entry against the source tensors
    (AGENTS.md hard rule 9: no silent approximation).
    """
    tool = shutil.which("iree-create-parameters")
    if tool is None:
        fail("iree-create-parameters not found (activate the export venv)")

    # Tied models: the archive holds only the source tensors; the runtime
    # aliases lm_head.weight -> model.embed_tokens.weight at load time
    # (runtime/src/params.cpp alias_tied_embeddings), so no zero-filled
    # duplicate is stored here.

    # --- step 1: skeleton via the tool (native dtype declarations) ----------
    decls = []
    for name, t in params:
        shape = "x".join(str(d) for d in t.shape) if t.ndim else "1"
        dtype = IRPA_DTYPE_NAME.get(t.dtype)
        if dtype is None:
            fail(f"unsupported dtype {t.dtype} for {name}")
        decls.append(f"--data={name}={shape}x{dtype}")

    skeleton = Path(tempfile.mkstemp(suffix=".irpa", prefix="irpa-skeleton-")[1])
    r = subprocess.run([tool, *decls, f"--output={skeleton}", "--quiet"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        fail(f"iree-create-parameters failed:\n{r.stderr[-2000:]}")

    # --- step 2: fill storage with the real bytes, verify -------------------
    data = bytearray(skeleton.read_bytes())
    skeleton.unlink()
    (version_major, version_minor, header_size, _next, _flags) = \
        struct.unpack_from("<HHQQQ", data, 4)
    if (version_major, version_minor, header_size) != \
            (IRPA_VERSION_MAJOR, IRPA_VERSION_MINOR, IRPA_HEADER_V0_SIZE):
        fail("unexpected IRPA skeleton header")
    (entry_count, entry_off, entry_len, meta_off, meta_len,
     storage_off, storage_len) = struct.unpack_from("<QQQQQQQ", data, 32)

    by_name = dict(params)
    filled = 0
    pos = entry_off
    for i in range(entry_count):
        (entry_size, entry_type, _flags, noff, nlen, _moff, _mlen,
         _align_req, soff, slen) = struct.unpack_from("<QIQQQQQQQQ", data, pos)
        pos += _align(entry_size, IRPA_ENTRY_ALIGNMENT)
        name = data[meta_off + noff: meta_off + noff + nlen].decode()
        if name not in by_name:
            fail(f"archive entry {name!r} has no source tensor")
        raw = _tensor_bytes(by_name[name])
        if len(raw) != slen:
            fail(f"{name}: skeleton size {slen} != source {len(raw)}")
        data[storage_off + soff: storage_off + soff + slen] = raw
        filled += 1

    out_path = out_dir / "model.irpa"
    out_path.write_bytes(bytes(data))

    # Verify: re-read the archive and compare every entry bit-exactly.
    verified = _verify_irpa(out_path, params, tied)
    print(f"    model.irpa {out_path.stat().st_size / 2**20:.0f} MiB, "
          f"{filled} entries, {verified} verified bit-exact "
          f"(native dtypes, target-independent)", flush=True)


def _verify_irpa(path: Path, params: list[tuple[str, torch.Tensor]],
                 tied: bool) -> int:
    data = path.read_bytes()
    (entry_count, entry_off, entry_len, meta_off, meta_len,
     storage_off, storage_len) = struct.unpack_from("<QQQQQQQ", data, 32)
    by_name = dict(params)
    verified = 0
    pos = entry_off
    for i in range(entry_count):
        (entry_size, _t, _f, noff, nlen, _moff, _mlen, _al,
         soff, slen) = struct.unpack_from("<QIQQQQQQQQ", data, pos)
        pos += _align(entry_size, IRPA_ENTRY_ALIGNMENT)
        name = data[meta_off + noff: meta_off + noff + nlen].decode()
        src = by_name[name]
        got = np.frombuffer(data, dtype=np.uint8, count=slen,
                            offset=storage_off + soff)
        want = np.frombuffer(_tensor_bytes(src), dtype=np.uint8)
        if not np.array_equal(got, want):
            fail(f"{name}: archive bytes differ from source -- aborting")
        verified += 1
    return verified


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", type=Path, help="HF model directory "
                    "(config.json + *.safetensors)")
    ap.add_argument("out", type=Path, help="artifact directory")
    ap.add_argument("--target", default="llvm-cpu",
                    help="IREE HAL target for the vmfb (default: llvm-cpu); "
                         "the irpa is independent of this")
    ap.add_argument("--prefill-len", type=int, default=128)
    args = ap.parse_args()

    if not args.model.is_dir():
        fail(f"model dir not found: {args.model}")
    args.out.mkdir(parents=True, exist_ok=True)

    n_params, n_vocab = build_vmfb(args.model, args.out, args.target,
                                   args.prefill_len)
    build_vocab(args.model, args.out, n_vocab)
    params = load_source_params(args.model)
    if len(params) != n_params:
        print(f"export-model: warning: {len(params)} safetensors tensors vs "
              f"{n_params} module parameters (tied/extra?)", file=sys.stderr)
    # tied flag: the HF config's tie_word_embeddings when present; otherwise
    # infer from the weights (tied <=> no lm_head.weight in the safetensors,
    # which is exactly when the runtime must alias embed -> lm_head).
    names = {n for n, _ in params}
    cfg_path = args.model / "config.json"
    if cfg_path.exists():
        cfg_tie = json.loads(cfg_path.read_text()).get("tie_word_embeddings")
        tied = bool(cfg_tie) if cfg_tie is not None else \
            "lm_head.weight" not in names
    else:
        tied = "lm_head.weight" not in names
    build_irpa(args.model, args.out, params, tied)
    build_config(args.model, args.out, args.target, n_vocab, tied, params)
    print(f"artifacts in {args.out}:")
    for p in sorted(args.out.iterdir()):
        print(f"  {p.name}  {p.stat().st_size / 2**20:.2f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())