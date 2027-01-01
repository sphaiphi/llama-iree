#!/usr/bin/env python3
"""Build functiongemma-270m-it IREE artifacts with iree-turbine + HF transformers.

Emits into an artifact dir:
  model.vmfb        traced gemma3 prefill_bs1 + decode_bs1 (iree-link'd),
                    code only -- weights are NOT embedded
  model.irpa        weights (turbine ParameterArchive, HF names)
  vocab.gguf        tokenizer-only GGUF (repo writer)
  llama_iree.json   artifact metadata (repo schema, written directly)

This is the spike path for the "full exporter" that compile.py's placeholder
is waiting for. It uses real HF transformers modules traced through
iree-turbine (aot.export) and compiled with iree-compile for llvm-cpu.

Weights are externalized (iree.turbine.aot.params.externalize_module_parameters)
so the traced globals become #flow.parameter.named refs and the vmfb carries
no weight bytes; the runtime (runtime/src/params.cpp + session.cpp) binds
them from model.irpa through the io_parameters user module. iree-compile is
additionally given --iree-parameter-export (the compiler-side export option)
so any surviving weight globals land in the archive instead of the vmfb.

Known deviations from the repo's ideal graph contract (documented, not faked):
  * The traced functions take (input_ids, position_ids) only. The runtime's
    eval.cpp also feeds slot_mapping/kv, which this module does not consume;
    KV lives inside the graph (prefill recomputes, decode carries fixed
    buffers). A llama.cpp-fork benchmark driver for this spike therefore
    drives the vmfb directly instead of through libllama-iree's eval path.
  * llama_iree.json is written directly (not via meta.build_config) because
    gemma3_text is not in SUPPORTED_ARCHITECTURES and gemma3's
    n_kv_head*head_dim != hidden_dim fails the contract check. Extending
    schema + meta.py + config.cpp together is the proper follow-up (AGENTS.md 4.8).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO = Path("/mnt/sdb/git/llama-iree")
sys.path.insert(0, str(REPO / "export"))

MODEL_DIR = Path("/mnt/sdb/model/google/functiongemma-270m-it")


def _strip_param_scope(mlir_text: str) -> str:
    """Drops turbine's forced "model" scope from #flow.parameter.named attrs.

    libllama-iree registers its io_parameters provider under the empty
    scope (runtime/src/params.cpp), so the graph must reference parameters
    without a scope prefix: #flow.parameter.named<"X"> not <"model"::"X">.
    """
    import re
    return re.sub(r'#flow\.parameter\.named<"model"::"([^"]+)">',
                  r'#flow.parameter.named<"\1">', mlir_text)


def compiler_version() -> str:
    compiler = shutil.which("iree-compile")
    out = subprocess.run([compiler, "--version"], capture_output=True, text=True)
    for line in out.stdout.splitlines():
        if "compiler version" in line:
            return line.split("compiler version")[1].split()[0]
    return "unknown"


def build(out_dir: Path, prompt_len: int = 128) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    from transformers import AutoModelForCausalLM

    from iree.turbine import aot

    print("==> loading model (float32, cpu)", flush=True)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32)
    model.eval()
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_heads = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    head_dim = getattr(cfg, "head_dim", None) or (cfg.hidden_size // n_heads)
    print(f"    {time.time() - t0:.1f}s; layers={n_layers} heads={n_heads} "
          f"kv={n_kv} head_dim={head_dim} vocab={cfg.vocab_size}", flush=True)

    # ------------------------------------------------------------------
    # Externalize the weights BEFORE tracing: turbine turns every
    # parameter into a #flow.parameter.named global instead of an inline
    # dense_resource, so the vmfb carries no weight bytes and the runtime
    # binds them from model.irpa at load time.
    #
    # NOTE: the external scope must be empty -- turbine's builder falls
    # back to "model" when external_scope="", but libllama-iree registers
    # its io_parameters provider under the empty scope (params.cpp), so
    # the scope is stripped after export (see _strip_param_scope).
    # ------------------------------------------------------------------
    from iree.turbine.aot.params import externalize_module_parameters

    externalize_module_parameters(model)

    # ------------------------------------------------------------------
    # One wrapper module exporting both functions in ONE trace. (Two
    # separately traced modules cannot be merged: each carries its own
    # dialect_resources blob and the merged stream.tensor.constant ops
    # fail during lowering.)
    #
    # prefill_bs1(ids[1,S], pos[1,S]) -> logits[1,S,V]
    # decode_bs1(ids[1,1], pos[1,1]) -> logits[1,1,V]
    #
    # NOTE: both are full recompute forwards (no KV cache I/O in this
    # spike ABI). decode_bs1 is therefore a BENCHMARK step measuring one
    # single-token invocation, not a generation-correct step; generation
    # correctness needs the cache-I/O contract (see module docstring).
    # ------------------------------------------------------------------
    class Step(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, position_ids):
            s = input_ids.shape[1]
            # Explicit 4-D bool causal mask: skips transformers' mask
            # creation, which is not vmap-traceable (masking_utils).
            am = torch.ones(1, 1, s, s, dtype=torch.bool).tril()
            out = self.m(input_ids=input_ids, position_ids=position_ids,
                         attention_mask=am, use_cache=False)
            return out.logits

    step = Step(model)
    ids = torch.ones(1, prompt_len, dtype=torch.int64)
    pos = torch.arange(prompt_len, dtype=torch.int64).view(1, prompt_len)
    ids1 = torch.ones(1, 1, dtype=torch.int64)
    pos1 = torch.ones(1, 1, dtype=torch.int64)

    # FxProgramsBuilder: multi-entrypoint export with shared (aliased)
    # constants, so one vmfb carries both functions and one weight copy.
    from iree.turbine.aot.fx_programs import FxProgramsBuilder

    t0 = time.time()
    fxb = FxProgramsBuilder(step)

    @fxb.export_program(args=(ids, pos), name="prefill_bs1")
    def prefill_fn(m, input_ids, position_ids):
        return m(input_ids, position_ids)

    @fxb.export_program(args=(ids1, pos1), name="decode_bs1")
    def decode_fn(m, input_ids, position_ids):
        return m(input_ids, position_ids)

    exp = aot.export(fxb)
    combined = out_dir / "model.mlir"
    combined.write_text(_strip_param_scope(str(exp.mlir_module)))
    print(f"    traced prefill_bs1+decode_bs1 in {time.time() - t0:.1f}s",
          flush=True)

    # ------------------------------------------------------------------
    # compile
    # ------------------------------------------------------------------
    t0 = time.time()
    f = out_dir / "model.vmfb"
    irpa = out_dir / "model.irpa"
    # --iree-parameter-export goes to a SCRATCH archive, never to the final
    # model.irpa: the archive must stay target-independent (written below by
    # ParameterArchiveBuilder from the HF weights), so compiler-exported
    # bytes -- which can depend on the backend -- are discarded here.
    import tempfile
    fd, scratch = tempfile.mkstemp(suffix=".irpa", prefix="fg-pe-")
    import os
    os.close(fd)
    r = subprocess.run(
        ["iree-compile", str(combined), "-o=" + str(f),
         "--iree-input-type=torch",
         "--iree-hal-target-backends=llvm-cpu",
         # Externalized weight globals that survive to the export pass go
         # to the scratch archive instead of the vmfb (runtime binds them
         # back via the io_parameters module from model.irpa).
         f"--iree-parameter-export={scratch}"],
        capture_output=True, text=True)
    os.unlink(scratch)
    print(f"    compile rc={r.returncode} in {time.time() - t0:.1f}s",
          flush=True)
    if r.returncode != 0:
        print(r.stderr[-4000:], file=sys.stderr)
        return 1
    combined.unlink()
    print(f"    model.vmfb ({f.stat().st_size / 2**20:.1f} MiB)", flush=True)

    # ------------------------------------------------------------------
    # weights -> model.irpa (turbine ParameterArchive; IREE-parseable).
    # The vmfb above references these names through #flow.parameter.named;
    # the archive is written from the HF weights only, so its content is
    # independent of the compile target backend.
    # ------------------------------------------------------------------
    from iree.turbine.aot.params import ParameterArchiveBuilder

    t0 = time.time()
    b = ParameterArchiveBuilder()
    b.add_module(model)
    b.save(str(irpa))
    print(f"    irpa written in {time.time() - t0:.1f}s "
          f"({irpa.stat().st_size / 2**20:.0f} MiB)", flush=True)

    # ------------------------------------------------------------------
    # vocab.gguf + llama_iree.json (repo contract, written directly)
    # ------------------------------------------------------------------
    from llama_iree_export.vocab import TokenizerData, write_vocab_gguf

    tok = TokenizerData.load(MODEL_DIR)
    n_vocab = write_vocab_gguf(out_dir / "vocab.gguf", tok, cfg.vocab_size)
    print(f"    vocab.gguf written ({n_vocab} tokens)", flush=True)

    from safetensors import safe_open
    params = {}
    with safe_open(str(MODEL_DIR / "model.safetensors"), framework="np") as f:
        for name in f.keys():
            t = f.get_tensor(name)
            dt = t.dtype
            st = {torch.float32: "f32", torch.bfloat16: "bf16",
                  torch.float16: "f16"}.get(dt)
            if st is None:  # safetensors may report e.g. torch.dtype('BF16')
                st = str(dt).split(".")[-1].lower()
                st = {"float32": "f32", "bfloat16": "bf16",
                      "float16": "f16"}[st]
            params[name] = {"dtype": st, "shape": list(t.shape)}

    meta = {
        "schema_version": 1,
        "tied": bool(cfg.tie_word_embeddings),
        "model": {
            "name": "functiongemma-270m-it",
            "architecture": "gemma3_text",
            "n_layer": n_layers,
            "n_head": n_heads,
            "n_kv_head": n_kv,
            "head_dim": head_dim,
            "hidden_dim": cfg.hidden_size,
            "intermediate_dim": cfg.intermediate_size,
            "n_vocab": n_vocab,
            "rope_theta": cfg.rope_theta,
            "rms_eps": cfg.rms_norm_eps,
        },
        "kv": {"max_ctx": cfg.max_position_embeddings, "page_size": 64,
               "kv_type": "f16"},
        "compile": {"target": "llvm-cpu",
                    "compiler_version": compiler_version()},
        "functions": {"prefill": ["prefill_bs1"], "decode": ["decode_bs1"]},
        "params": params,
        "vocab": {"file": "vocab.gguf"},
        "hf_name": "google/functiongemma-270m-it",
    }
    (out_dir / "llama_iree.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("    wrote llama_iree.json", flush=True)
    print(f"    artifacts in {out_dir}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefill-len", type=int, default=128)
    args = ap.parse_args()
    raise SystemExit(build(args.out, args.prefill_len))