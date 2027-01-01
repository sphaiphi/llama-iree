"""Artifact contract: the writer side of llama_iree.json.

AGENTS.md 4.8: the contract changes in three places at once -- this file,
`schemas/llama_iree.schema.json` and `runtime/src/config.cpp`. Bump
SCHEMA_VERSION on any breaking change.

The document shape (nested model/kv/compile/functions/params) is normative;
tests/export/test_artifact_contract.py checks all three sides agree.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "schemas" / "llama_iree.schema.json"

SCHEMA_VERSION = 1

ARTIFACT_NAME = "llama_iree.json"
MODULE_NAME = "model.vmfb"
WEIGHTS_NAME = "model.irpa"
VOCAB_NAME = "vocab.gguf"

# Top-level fields every llama_iree.json must carry (schema "required").
REQUIRED_TOP_LEVEL = (
    "schema_version",
    "model",
    "kv",
    "compile",
    "functions",
    "params",
)

# dtype strings accepted in params entries and by the runtime.
VALID_DTYPES = frozenset(
    {"f32", "f16", "bf16", "i8", "u8", "i16", "i32", "i64", "u4"}
)

VALID_KV_TYPES = frozenset({"f16", "q8_0", "q4_0"})

# Model architectures with a Step wrapper in models/. gemma3_text is exported
# by tests/spike/build_fg_artifact.py (KV lives inside the graph); the runtime
# treats architectures as opaque metadata, so the schema accepts any name.
SUPPORTED_ARCHITECTURES = frozenset({"llama", "gemma3_text"})

# Weight layouts this exporter can produce.
SUPPORTED_QUANT_FORMATS = frozenset({"none", "qlinear4", "gptq", "awq"})


def function_name(kind: str, bs: int) -> str:
    """prefill/decode + bucket -> exported function name."""
    if kind not in ("prefill", "decode"):
        raise ValueError(f"kind must be prefill or decode, got {kind!r}")
    if bs < 1:
        raise ValueError("batch size must be >= 1")
    return f"{kind}_bs{bs}"


@dataclass(frozen=True)
class ModelMeta:
    """The `model` block."""

    name: str
    architecture: str
    n_layer: int
    n_head: int
    n_kv_head: int
    head_dim: int
    hidden_dim: int
    intermediate_dim: int
    n_vocab: int
    rope_theta: float
    rms_eps: float = 1e-5

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "architecture": self.architecture,
            "n_layer": self.n_layer,
            "n_head": self.n_head,
            "n_kv_head": self.n_kv_head,
            "head_dim": self.head_dim,
            "hidden_dim": self.hidden_dim,
            "intermediate_dim": self.intermediate_dim,
            "n_vocab": self.n_vocab,
            "rope_theta": self.rope_theta,
            "rms_eps": self.rms_eps,
        }

    def validate(self) -> list[str]:
        problems: list[str] = []
        for f in ("n_layer", "n_head", "n_kv_head", "head_dim", "hidden_dim",
                  "intermediate_dim", "n_vocab"):
            if getattr(self, f) <= 0:
                problems.append(f"model.{f} must be > 0")
        if self.n_head % self.n_kv_head != 0:
            problems.append("model.n_head must be a multiple of model.n_kv_head")
        # NOTE: n_kv_head * head_dim == hidden_dim is deliberately NOT checked
        # here or in the schema/runtime: gemma3_text (1 kv head * 256 != 640
        # hidden) is a real shape the runtime must accept. The runtime does not
        # compute attention, so the identity buys it nothing.
        if self.rope_theta <= 0:
            problems.append("model.rope_theta must be > 0")
        if self.architecture not in SUPPORTED_ARCHITECTURES:
            problems.append(
                f"unsupported architecture {self.architecture!r}; "
                f"supported: {sorted(SUPPORTED_ARCHITECTURES)}")
        return problems


@dataclass(frozen=True)
class KvMeta:
    max_ctx: int
    page_size: int
    kv_type: str = "f16"
    head_dim: int = 0

    def to_dict(self) -> dict[str, Any]:
        out = {"max_ctx": self.max_ctx, "page_size": self.page_size,
               "kv_type": self.kv_type}
        if self.head_dim:
            out["head_dim"] = self.head_dim
        return out

    def validate(self) -> list[str]:
        problems = []
        if self.max_ctx <= 0:
            problems.append("kv.max_ctx must be > 0")
        if self.page_size <= 0:
            problems.append("kv.page_size must be > 0")
        if self.kv_type not in VALID_KV_TYPES:
            problems.append(
                f"kv.kv_type {self.kv_type!r} not in {sorted(VALID_KV_TYPES)}")
        return problems


@dataclass(frozen=True)
class ParamMeta:
    dtype: str
    shape: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"dtype": self.dtype, "shape": list(self.shape)}

    def validate(self, name: str) -> list[str]:
        problems = []
        if self.dtype not in VALID_DTYPES:
            problems.append(f"params.{name}.dtype {self.dtype!r} not valid")
        if not self.shape or any(d <= 0 for d in self.shape):
            problems.append(f"params.{name}.shape must be positive")
        return problems


def build_config(
    model: ModelMeta,
    *,
    decode_bs: Sequence[int],
    prefill_bs: Sequence[int] = (),
    max_ctx: int = 4096,
    page_size: int = 64,
    kv_type: str = "f16",
    target: str = "llvm-cpu",
    compiler_version: str = "unknown",
    params: Mapping[str, ParamMeta] = {},
    tied: bool = False,
    quant: Mapping[str, Any] | None = None,
    vocab_file: str = VOCAB_NAME,
) -> dict[str, Any]:
    """Assembles the full llama_iree.json document and validates it.

    Raises ValueError listing every problem found.
    """
    problems = model.validate()
    problems += KvMeta(max_ctx, page_size, kv_type).validate()
    problems += [p for name, pm in params.items() for p in pm.validate(name)]

    decode = sorted(decode_bs)
    prefill = sorted(prefill_bs)
    if not decode:
        problems.append("functions.decode must not be empty")
    if any(b <= previous for previous, b in zip(decode, decode[1:])):
        problems.append("decode_bs must be strictly ascending")
    if any(b <= previous for previous, b in zip(prefill, prefill[1:])):
        problems.append("prefill_bs must be strictly ascending")
    if quant is not None and quant.get("act_order"):
        problems.append("quant.act_order is not supported (AGENTS.md 6)")
    if quant is not None and quant.get("format") not in SUPPORTED_QUANT_FORMATS:
        problems.append(
            f"quant.format {quant.get('format')!r} not in "
            f"{sorted(SUPPORTED_QUANT_FORMATS)}")

    if problems:
        raise ValueError("invalid artifact metadata:\n  " + "\n  ".join(problems))

    doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model": model.to_dict(),
        "kv": {"max_ctx": max_ctx, "page_size": page_size, "kv_type": kv_type},
        "compile": {"target": target, "compiler_version": compiler_version},
        "functions": {
            "prefill": [function_name("prefill", b) for b in prefill],
            "decode": [function_name("decode", b) for b in decode],
        },
        "params": {name: pm.to_dict() for name, pm in params.items()},
    }
    if tied:
        doc["tied"] = True
    if quant is not None:
        doc["quant"] = dict(quant)
    if vocab_file:
        doc["vocab"] = {"file": vocab_file}
    return doc


def validate_meta(doc: Mapping[str, Any]) -> None:
    """Checks an existing document (e.g. read back from disk)."""
    for f in REQUIRED_TOP_LEVEL:
        if f not in doc:
            raise ValueError(f"llama_iree.json is missing {f!r}")
    if doc["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"schema_version {doc['schema_version']} != {SCHEMA_VERSION}")
    fields = ModelMeta.__dataclass_fields__
    problems = ModelMeta(**{k: v for k, v in doc["model"].items()
                            if k in fields}).validate()
    problems += KvMeta(doc["kv"]["max_ctx"], doc["kv"]["page_size"],
                       doc["kv"]["kv_type"]).validate()
    if not doc["functions"].get("decode"):
        problems.append("functions.decode must not be empty")
    if problems:
        raise ValueError("invalid artifact metadata:\n  " + "\n  ".join(problems))


def dump(doc: Mapping[str, Any]) -> str:
    return json.dumps(doc, indent=2)