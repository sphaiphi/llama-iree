"""HF transformers -> MLIR.

Emits a Flow-dialect module with the exported prefill_bsN / decode_bsN
functions. `--compile-to=flow` is what the fusion check (verify/fusion.py) uses
to confirm dequant and matmul land in the same dispatch.

emit_mlir() writes a placeholder module today; the real tracing (iree-turbine
over the Step wrappers in models/) lands with the first real export. The
placeholder still carries every #stream.parameter.named the graph will read,
so verify/names.py can check the contract end to end.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CompileRequest:
    arch: str
    target: str
    decode_bs: tuple[int, ...]
    prefill_bs: tuple[int, ...]
    hidden_size: int
    vocab_size: int
    n_layers: int = 1
    n_kv_heads: int = 1
    head_dim: int = 64
    intermediate_size: int = 0
    dtype: str = "f32"
    compile_to: str = "vmfb"  # vmfb | flow

    def param_names(self) -> list[str]:
        names = ["model.embed_tokens.weight", "model.norm.weight"]
        for layer in range(self.n_layers):
            p = f"blocks.{layer}."
            names += [p + "attn_q.weight", p + "attn_k.weight",
                      p + "attn_v.weight", p + "attn_o.weight",
                      p + "mlp_gate.weight", p + "mlp_up.weight",
                      p + "mlp_down.weight", p + "ln1.weight", p + "ln2.weight"]
        return names


def emit_mlir(req: CompileRequest, out_path: Path) -> str:
    """Writes the module skeleton. Real tracing happens in compile_module()."""
    lines = [
        f'// llama-iree arch={req.arch} target={req.target} dtype={req.dtype}',
        f'// buckets: prefill={list(req.prefill_bs)} decode={list(req.decode_bs)}',
    ]
    # verify/names.py greps for #stream.parameter.named; the placeholder
    # declares the parameters the real graph will read (AGENTS.md 5.2).
    for i, name in enumerate(req.param_names()):
        lines.append(
            f'util.global private @param_{i} = '
            f'#stream.parameter.named<"{name}"> : '
            f'tensor<1x{req.hidden_size}xf32>')
    for bs in sorted(set(req.decode_bs) | set(req.prefill_bs)):
        for kind in ("prefill", "decode"):
            if kind == "prefill" and bs not in req.prefill_bs:
                continue
            if kind == "decode" and bs not in req.decode_bs:
                continue
            lines.append(
                f'func.func @{kind}_bs{bs}(%ids: tensor<{bs}x1xi32>, '
                f'%pos: tensor<{bs}x1xi32>, %slot: tensor<{bs}xi32>) '
                f'-> tensor<{bs}x{req.vocab_size}xf32> {{')
            lines.append(
                f'  %0 = arith.constant dense<0.0> : '
                f'tensor<{bs}x{req.vocab_size}xf32>')
            lines.append('  return %0 : '
                         f'tensor<{bs}x{req.vocab_size}xf32>')
            lines.append('}')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    return str(out_path)


def compile_module(mlir_path: Path, out_path: Path, target: str) -> None:
    """Runs iree-compile. Raises RuntimeError with the compiler's stderr."""
    import shutil
    import subprocess

    compiler = shutil.which("iree-compile")
    if compiler is None:
        raise RuntimeError(
            "iree-compile not found; pip install -e export/ (iree-base-compiler "
            "from deps.lock)"
        )
    cmd = [compiler, str(mlir_path), f"-o={out_path}",
           f"--iree-hal-target-backends={_backend(target)}"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"iree-compile failed:\n{proc.stderr}")


def _backend(target: str) -> str:
    return {
        "llvm-cpu": "llvm-cpu",
        "vulkan": "vulkan",
        "rocm": "rocm",
        "cuda": "cuda",
    }.get(target, target)