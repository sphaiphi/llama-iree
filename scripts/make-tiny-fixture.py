#!/usr/bin/env python3
"""make-tiny-fixture.py -- regenerate tests/fixtures/tiny-llama-hf weights.

The fixture weights are random (never real model data) and stay untracked
per AGENTS.md hard rule 7 (no weights in git). This recreates them
deterministically: BF16, tied embeddings (no lm_head.weight), matching
tests/fixtures/tiny-llama-hf/config.json.

Usage: scripts/make-tiny-fixture.py [fixture-dir]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file


def main() -> int:
    fixture = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        Path(__file__).resolve().parent.parent / "tests/fixtures/tiny-llama-hf"
    cfg = json.loads((fixture / "config.json").read_text())
    torch.manual_seed(0)  # deterministic fixture
    V, H, I = cfg["vocab_size"], cfg["hidden_size"], cfg["intermediate_size"]
    L = cfg["num_hidden_layers"]
    dt = torch.bfloat16
    t = {"model.embed_tokens.weight": torch.randn(V, H, dtype=dt) * 0.02}
    for l in range(L):
        p = f"model.layers.{l}."
        for proj in ("q", "k", "v", "o"):
            t[p + f"self_attn.{proj}_proj.weight"] = \
                torch.randn(H, H, dtype=dt) * 0.02
        for proj in ("gate", "up"):
            t[p + f"mlp.{proj}_proj.weight"] = torch.randn(I, H, dtype=dt) * 0.02
        t[p + "mlp.down_proj.weight"] = torch.randn(H, I, dtype=dt) * 0.02
        t[p + "input_layernorm.weight"] = torch.ones(H, dtype=dt)
        t[p + "post_attention_layernorm.weight"] = torch.ones(H, dtype=dt)
    t["model.norm.weight"] = torch.ones(H, dtype=dt)
    # tied: no lm_head.weight (config tie_word_embeddings=true)
    save_file(t, str(fixture / "model.safetensors"),
              metadata={"format": "pt"})
    print(f"wrote {fixture / 'model.safetensors'} "
          f"({len(t)} tensors, bf16, tied)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())