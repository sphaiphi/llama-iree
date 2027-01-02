"""Llama-family Step wrapper (LLAMA_IREE_ARCH=llama).

Reuses the transformers Llama submodules; the KV cache is an explicit
(batch, n_kv_head, seq, head_dim) tensor pair that is returned, not mutated.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import StepModule, TinyConfig


class LlamaStep:
    """Traces prefill_bsN / decode_bsN for one Llama-shaped model."""

    def __init__(self, cfg: TinyConfig, weights: dict[str, np.ndarray]):
        self.cfg = cfg
        self.weights = weights
        self.module = StepModule("llama")
        for bs in (1, 2, 4, 8):
            self.module.register(f"prefill_bs{bs}", self._prefill)
            self.module.register(f"decode_bs{bs}", self._decode)

    # -- shapes ------------------------------------------------------------
    def prefill_shapes(self, bs: int) -> dict[str, tuple[int, ...]]:
        c = self.cfg
        return {
            "input_ids": (bs, None),          # None = up to max_ctx
            "position_ids": (bs, None),
            "slot_mapping": (bs, None),
            "kv_k": (bs, c.num_kv_heads, None, c.head_dim),
            "kv_v": (bs, c.num_kv_heads, None, c.head_dim),
            "logits": (bs, c.vocab_size),
        }

    def decode_shapes(self, bs: int) -> dict[str, tuple[int, ...]]:
        c = self.cfg
        return {
            "input_ids": (bs, 1),
            "position_ids": (bs, 1),
            "slot_mapping": (bs, 1),
            "kv_k": (bs, c.num_kv_heads, None, c.head_dim),
            "kv_v": (bs, c.num_kv_heads, None, c.head_dim),
            "logits": (bs, c.vocab_size),
        }

    # -- traced functions (iree-turbine at export time) --------------------
    def _prefill(self, input_ids: np.ndarray, position_ids: np.ndarray,
                 slot_mapping: np.ndarray, kv: tuple) -> tuple:
        raise NotImplementedError("traced by iree-turbine at export time")

    def _decode(self, input_ids: np.ndarray, position_ids: np.ndarray,
                slot_mapping: np.ndarray, kv: tuple) -> tuple:
        raise NotImplementedError("traced by iree-turbine at export time")

    # -- numpy reference forward (tests/e2e/check_logits.py) ---------------
    def forward_torch(self, input_ids: np.ndarray,
                      position_ids: np.ndarray) -> np.ndarray:
        """Pure-numpy reference for one prefill; logits [bs, n_vocab].

        Deliberately simple (no KV paging): the e2e test feeds a fresh
        sequence, so kv can stay empty here.
        """
        cfg = self.cfg
        w = self.weights
        x = _embed(w, input_ids)
        for layer in range(cfg.n_layers):
            p = f"blocks.{layer}."
            x = _rms(x, w[p + "ln1.weight"], cfg.rms_norm_eps)
            x = x + _attn(x, w, p, cfg, position_ids)
            x = _rms(x, w[p + "ln2.weight"], cfg.rms_norm_eps)
            x = x + _mlp(x, w, p)
        x = _rms(x, w["model.norm.weight"], cfg.rms_norm_eps)
        head = w.get("lm_head.weight", w["model.embed_tokens.weight"])
        return x @ head.T


def _embed(w, ids):
    return w["model.embed_tokens.weight"][ids]


def _rms(x, weight, eps):
    var = (x.astype(np.float64) ** 2).mean(axis=-1, keepdims=True)
    return (x / np.sqrt(var + eps) * weight).astype(np.float32)


def _split_heads(x, n_kv, d):
    bs, seq, _ = x.shape
    return x.reshape(bs, seq, n_kv, d).transpose(0, 2, 1, 3)


def _merge_heads(x):
    bs, n_kv, seq, d = x.shape
    return x.transpose(0, 2, 1, 3).reshape(bs, seq, n_kv * d)


def _rope(x, pos, theta):
    # x: [bs, n_kv, seq, d]; rotate halves with the standard Llama schedule.
    bs, n_kv, seq, d = x.shape
    half = d // 2
    freqs = 1.0 / (theta ** (np.arange(half, dtype=np.float64) * 2 / d))
    angles = pos[:, :, None].astype(np.float64) * freqs[None, None, :]
    cos, sin = np.cos(angles), np.sin(angles)
    x1, x2 = x[..., :half].astype(np.float64), x[..., half:].astype(np.float64)
    out = np.empty_like(x, dtype=np.float64)
    out[..., :half] = x1 * cos - x2 * sin
    out[..., half:] = x1 * sin + x2 * cos
    return out.astype(np.float32)


def _attn(x, w, p, cfg, pos):
    q = x @ w[p + "attn_q.weight"].T
    k = x @ w[p + "attn_k.weight"].T
    v = x @ w[p + "attn_v.weight"].T
    qh = _split_heads(q, cfg.num_kv_heads, cfg.head_dim)
    kh = _split_heads(k, cfg.num_kv_heads, cfg.head_dim)
    vh = _split_heads(v, cfg.num_kv_heads, cfg.head_dim)
    qh = _rope(qh, pos, cfg.rope_theta)
    kh = _rope(kh, pos, cfg.rope_theta)
    scale = 1.0 / np.sqrt(cfg.head_dim)
    scores = (qh @ kh.transpose(0, 1, 3, 2)) * scale
    # Causal mask.
    seq = qh.shape[2]
    mask = np.triu(np.ones((seq, seq), dtype=bool), 1)
    scores = np.where(mask[None, None], -np.inf, scores)
    scores -= scores.max(axis=-1, keepdims=True)
    e = np.exp(scores)
    attn = (e / e.sum(axis=-1, keepdims=True)) @ vh
    return _merge_heads(attn) @ w[p + "attn_o.weight"].T


def _mlp(x, w, p):
    gate = x @ w[p + "mlp_gate.weight"].T
    up = x @ w[p + "mlp_up.weight"].T
    return (_silu(gate) * up) @ w[p + "mlp_down.weight"].T


def _silu(x):
    return x / (1.0 + np.exp(-x.astype(np.float64))).astype(np.float32)


def param_names(cfg: TinyConfig) -> list[str]:
    """Every parameter the graph reads; verify/names.py checks these exist.

    Compact blocks.* names, matching tiny_weights() and the verify tests.
    """
    c = cfg
    names = ["model.embed_tokens.weight", "model.norm.weight"]
    for layer in range(c.n_layers):
        p = f"blocks.{layer}."
        names += [
            p + "attn_q.weight",
            p + "attn_k.weight",
            p + "attn_v.weight",
            p + "attn_o.weight",
            p + "mlp_gate.weight",
            p + "mlp_up.weight",
            p + "mlp_down.weight",
            p + "ln1.weight",
            p + "ln2.weight",
        ]
    if not c.tie_word_embeddings:
        names.append("lm_head.weight")
    return names


def build(cfg: TinyConfig, weights: dict[str, np.ndarray]) -> Any:
    return LlamaStep(cfg, weights)