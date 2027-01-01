"""HF folder -> model.vmfb + model.irpa + vocab.gguf + llama_iree.json.

One entry point for both sources:
  * export_hf(hf_dir, ...)   real HF transformers model (weights on disk)
  * build_tiny(fixture, ...) tests/fixtures/tiny-<family> (weights generated)

Both funnel into build_model(); the tiny path only differs in where the
tensors come from and that no tokenizer.json exists.
"""

from __future__ import annotations

import importlib.metadata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import compile as compile_mod
from . import params as params_mod
from . import vocab as vocab_mod
from .meta import (
    ARTIFACT_NAME,
    MODULE_NAME,
    SCHEMA_VERSION,
    VOCAB_NAME,
    WEIGHTS_NAME,
    ModelMeta,
    ParamMeta,
    build_config,
    validate_meta,
)
from .models import TinyConfig, resolve, tiny_weights


@dataclass
class BuildResult:
    out_dir: Path
    meta: dict[str, Any]

    def summary(self) -> str:
        m = self.meta
        return (f"{m['model']['architecture']} target={m['compile']['target']} "
                f"decode={m['functions']['decode']} "
                f"schema={m['schema_version']}")


def build_model(
    src_dir: Path,
    out_dir: Path,
    *,
    target: str = "llvm-cpu",
    decode_bs: Sequence[int] = (1, 2),
    prefill_bs: Sequence[int] = (),
    device: str = "local-task",
    kv_type: str = "f16",
    dtype: str = "float32",
    compile_to: str = "vmfb",
    verify: bool = True,
    jobs: int = 0,
    seed: int = 0,
    name: str | None = None,
    tiny: bool = False,
    do_compile: bool = True,
) -> BuildResult:
    """Exports |src_dir| into |out_dir|. Raises on any unsupported variant."""
    src_dir = Path(src_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_dict = params_mod.read_config(src_dir)
    model_type = cfg_dict.get("model_type", "llama")
    resolve(model_type)  # raises NotImplementedError for unknown families

    cfg = TinyConfig.from_dict(cfg_dict)
    if tiny:
        tensors = tiny_weights(cfg, seed=seed)
    else:
        tensors = _load_or_generate(src_dir, cfg, seed)

    # --- weights -----------------------------------------------------------
    entries = [(params_mod.ParamSpec(n, _st_dtype(cfg_dict),
                                     [int(d) for d in a.shape]), a)
               for n, a in sorted(tensors.items())]
    if cfg.tie_word_embeddings:
        entries = params_mod.rename_tied_lm_head(entries)
    weights_size = params_mod.write_irpa(out_dir / WEIGHTS_NAME, entries)

    # --- graph -------------------------------------------------------------
    req = compile_mod.CompileRequest(
        arch=model_type, target=target, dtype=_graph_dtype(dtype),
        decode_bs=tuple(sorted(decode_bs)),
        prefill_bs=tuple(sorted(prefill_bs)),
        hidden_size=cfg.hidden_size, vocab_size=cfg.vocab_size,
        n_layers=cfg.n_layers, n_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim, intermediate_size=cfg.intermediate_size,
        compile_to=compile_to,
    )
    mlir = out_dir / "model.mlir"
    compile_mod.emit_mlir(req, mlir)
    if do_compile and compile_to == "vmfb":
        # Weights live in the IRPA (written above), never in the vmfb: pass
        # --iree-parameter-export so the compiler externalizes any weight
        # globals that survive to the export pass.
        compile_mod.compile_module(mlir, out_dir / MODULE_NAME, target,
                                   irpa_path=out_dir / WEIGHTS_NAME)

    # --- tokenizer ---------------------------------------------------------
    tokenizer_path = src_dir / "tokenizer.json"
    tokenizer = (vocab_mod.TokenizerData.load(src_dir)
                 if tokenizer_path.is_file()
                 else vocab_mod.tiny_tokenizer(cfg.vocab_size))
    n_vocab = vocab_mod.write_vocab_gguf(out_dir / VOCAB_NAME, tokenizer,
                                         cfg.vocab_size)

    # --- metadata ----------------------------------------------------------
    meta = build_config(
        ModelMeta(
            name=name or src_dir.name,
            architecture=model_type,
            n_layer=cfg.n_layers,
            n_head=cfg.num_heads,
            n_kv_head=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            hidden_dim=cfg.hidden_size,
            intermediate_dim=cfg.intermediate_size,
            n_vocab=n_vocab,
            rope_theta=cfg.rope_theta,
            rms_eps=cfg.rms_norm_eps,
        ),
        decode_bs=sorted(decode_bs),
        prefill_bs=sorted(prefill_bs),
        max_ctx=cfg.max_position_embeddings,
        page_size=64,
        kv_type=_kv_st(kv_type),
        target=target,
        compiler_version=_compiler_version(),
        params={spec.name: ParamMeta(_artifact_dtype(spec.dtype),
                                     tuple(spec.shape))
                for spec, _ in entries},
        tied=cfg.tie_word_embeddings,
        vocab_file=VOCAB_NAME,
    )
    validate_meta(meta)
    (out_dir / ARTIFACT_NAME).write_text(_dump_json(meta) + "\n")

    # Keep the source config alongside the artifact: the e2e reference
    # (tests/e2e/check_logits.py) reconstructs the tiny model from it.
    src_config = src_dir / "config.json"
    if src_config.is_file():
        (out_dir / "config.json").write_text(src_config.read_text())

    if verify:
        _verify(out_dir, mlir, meta, cfg)

    return BuildResult(out_dir=out_dir, meta=meta)


def export_hf(hf_dir: Path, out_dir: Path, *, dtype: str = "float32",
              **kwargs: Any) -> dict[str, Any]:
    return build_model(hf_dir, out_dir, dtype=dtype, **kwargs).meta


def build_tiny(fixture_dir: Path, out_dir: Path, **kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("tiny", True)
    return build_model(fixture_dir, out_dir, **kwargs).meta


# --- helpers ---------------------------------------------------------------

def _load_or_generate(hf_dir: Path, cfg: TinyConfig, seed: int):
    """Uses real weights when present, random ones otherwise (CI fixtures)."""
    if list(Path(hf_dir).glob("*.safetensors")):
        return params_mod.read_safetensors_dir(hf_dir)
    return tiny_weights(cfg, seed=seed)


def _st_dtype(cfg_dict: dict) -> str:
    torch_dtype = cfg_dict.get("torch_dtype", "float32")
    return {"float32": "F32", "bfloat16": "BF16", "float16": "F16"}[torch_dtype]


# safetensors-style dtype (params.py / IRPA) -> artifact dtype (schema enum).
_ST_TO_ARTIFACT = {
    "F32": "f32", "F16": "f16", "BF16": "bf16",
    "I8": "i8", "U8": "u8", "I16": "i16", "I32": "i32", "I64": "i64",
}


def _artifact_dtype(st_dtype: str) -> str:
    try:
        return _ST_TO_ARTIFACT[st_dtype]
    except KeyError:
        raise NotImplementedError(
            f"dtype {st_dtype!r} has no artifact representation") from None


def _graph_dtype(dtype: str) -> str:
    return {"float32": "f32", "bfloat16": "bf16", "float16": "f16"}[dtype]


def _kv_st(kv_type: str) -> str:
    # The artifact stores the KV dtype name directly (schema enum).
    return kv_type


def _compiler_version() -> str:
    # The runtime validates this against the pinned IREE release (deps.lock).
    # Pre-release wheels report e.g. "3.15.0" via metadata while the actual
    # compiler is "3.15.0rc20261212", so prefer asking the tool itself.
    try:
        import shutil
        import subprocess
        compiler = shutil.which("iree-compile")
        if compiler:
            out = subprocess.run([compiler, "--version"], capture_output=True,
                                 text=True, timeout=60)
            for line in out.stdout.splitlines():
                if "compiler version" in line:
                    return line.split("compiler version")[1].split()[0]
    except Exception:
        pass
    try:
        return importlib.metadata.version("iree-base-compiler")
    except Exception:
        return "unknown"


def _verify(out_dir: Path, mlir: Path, meta: dict, cfg: TinyConfig) -> None:
    """Name check: every #stream.parameter.named must exist in the IRPA."""
    from .verify.names import check_parameter_names

    check_parameter_names(mlir, meta["params"].keys(),
                          tied=meta.get("tied", False))


def _dump_json(obj: Any) -> str:
    import json

    return json.dumps(obj, indent=2, sort_keys=False)