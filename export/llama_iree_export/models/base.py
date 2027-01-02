"""Shared Step-wrapper plumbing.

A Step wrapper (AGENTS.md 5.2) reuses the transformers submodules and takes the
KV cache as EXPLICIT tensors -- no in-place cache mutation, no dynamic shapes
beyond the exported batch buckets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Every exported function has this signature (LLAMA_IREE_FUNCTION_*).
PREFILL_INPUTS = ("input_ids", "position_ids", "slot_mapping", "kv")
DECODE_INPUTS = PREFILL_INPUTS
OUTPUTS = ("logits", "kv")


@dataclass
class TinyConfig:
    """Minimal config for tests/fixtures/tiny-<family> and real HF models.

    Field names follow the Llama fixture (tests/fixtures/tiny-llama) so both
    paths share one shape: model_type, n_layers, num_heads, num_kv_heads,
    head_dim, hidden_size, intermediate_size, vocab_size,
    max_position_embeddings, kv_type.
    """

    model_type: str = "llama"
    vocab_size: int = 0
    hidden_size: int = 0
    intermediate_size: int = 0
    n_layers: int = 0
    num_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    max_position_embeddings: int = 0
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = False
    kv_type: str = "f16"

    @classmethod
    def from_json(cls, path) -> "TinyConfig":
        import json
        from pathlib import Path

        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "TinyConfig":
        heads = cfg.get("num_heads", cfg.get("num_attention_heads", 0))
        kv_heads = cfg.get("num_kv_heads",
                           cfg.get("num_key_value_heads", heads))
        return cls(
            model_type=cfg.get("model_type", "llama"),
            vocab_size=cfg["vocab_size"],
            hidden_size=cfg["hidden_size"],
            intermediate_size=cfg["intermediate_size"],
            n_layers=cfg.get("n_layers", cfg.get("num_hidden_layers", 0)),
            num_heads=heads,
            num_kv_heads=kv_heads,
            head_dim=cfg.get("head_dim", hidden_safe(heads, cfg["hidden_size"])),
            max_position_embeddings=cfg["max_position_embeddings"],
            rms_norm_eps=cfg.get("rms_norm_eps", 1e-5),
            rope_theta=cfg.get("rope_theta", 10000.0),
            tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
            kv_type=cfg.get("kv_type", "f16"),
        )


def hidden_safe(num_heads: int, hidden_size: int) -> int:
    return hidden_size // max(1, num_heads)


@dataclass
class StepModule:
    """Registry of exported functions for one architecture."""

    name: str
    functions: dict[str, Any] = field(default_factory=dict)

    def register(self, fn_name: str, fn: Any) -> None:
        if fn_name in self.functions:
            raise ValueError(f"duplicate function {fn_name}")
        self.functions[fn_name] = fn

    def export_names(self) -> list[str]:
        return sorted(self.functions)


def tiny_weights(cfg: TinyConfig, seed: int = 0) -> dict[str, np.ndarray]:
    """Deterministic random weights for tests/fixtures (no downloads, no git).

    Names use the compact blocks.* form the verify tests check
    (tests/export/test_fixtures.py); the real HF export keeps transformers'
    model.layers.N.self_attn.* names and maps them in compile.py.
    """
    rng = np.random.default_rng(seed)

    def rand(*shape: int, scale: float = 0.02) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    h, i = cfg.hidden_size, cfg.intermediate_size
    l, n_kv = cfg.n_layers, cfg.num_kv_heads
    d = cfg.head_dim

    w = {
        "model.embed_tokens.weight": rand(cfg.vocab_size, h),
        "model.norm.weight": np.ones(h, dtype=np.float32),
    }
    for layer in range(l):
        p = f"blocks.{layer}."
        w[p + "attn_q.weight"] = rand(n_kv * d, h)
        w[p + "attn_k.weight"] = rand(n_kv * d, h)
        w[p + "attn_v.weight"] = rand(n_kv * d, h)
        w[p + "attn_o.weight"] = rand(h, n_kv * d)
        w[p + "mlp_gate.weight"] = rand(i, h)
        w[p + "mlp_up.weight"] = rand(i, h)
        w[p + "mlp_down.weight"] = rand(h, i)
        w[p + "ln1.weight"] = np.ones(h, dtype=np.float32)
        w[p + "ln2.weight"] = np.ones(h, dtype=np.float32)

    if not cfg.tie_word_embeddings:
        w["lm_head.weight"] = rand(cfg.vocab_size, cfg.hidden_size)
    return w