"""The tiny fixture must stay usable and consistent with the schema."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "tiny-llama"


def test_fixture_has_config_only() -> None:
    """Weights are generated in CI, never committed (AGENTS.md 4.7)."""
    assert (FIXTURE / "config.json").is_file()
    for pattern in ("*.gguf", "*.irpa", "*.vmfb", "*.safetensors"):
        assert not list(FIXTURE.glob(pattern)), f"fixture must not contain {pattern}"


def test_fixture_is_a_valid_tiny_config() -> None:
    from llama_iree_export.models.base import TinyConfig

    cfg = TinyConfig.from_json(FIXTURE / "config.json")
    assert cfg.model_type == "llama"
    assert cfg.vocab_size == 64
    assert cfg.n_layers == 2
    # head_dim * num_heads must equal hidden_size for the Llama wrapper.
    assert cfg.head_dim * cfg.num_heads == cfg.hidden_size


def test_fixture_generates_deterministic_weights(tiny_config) -> None:
    from llama_iree_export.models.base import tiny_weights

    a = tiny_weights(tiny_config)
    b = tiny_weights(tiny_config)
    assert sorted(a) == sorted(b)
    for name in a:
        assert (a[name] == b[name]).all(), name


def test_fixture_weights_cover_every_graph_parameter(tiny_config) -> None:
    from llama_iree_export.models.base import tiny_weights
    from llama_iree_export.verify.names import missing_names

    weights = tiny_weights(tiny_config)
    graph = [
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
        "blocks.0.attn_q.weight",
        "blocks.0.attn_k.weight",
        "blocks.0.attn_v.weight",
        "blocks.0.attn_o.weight",
        "blocks.0.mlp_gate.weight",
        "blocks.0.mlp_up.weight",
        "blocks.0.mlp_down.weight",
    ]
    # tie_word_embeddings is true, so lm_head is allowed to be absent.
    assert not missing_names(graph, list(weights), tied=True)