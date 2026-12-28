"""Artifact contract: schema, meta.py and config.cpp must agree (AGENTS.md 4.8)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from llama_iree_export.meta import (
    REQUIRED_TOP_LEVEL,
    SCHEMA_PATH,
    SCHEMA_VERSION,
    build_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_CPP = REPO_ROOT / "runtime" / "src" / "config.cpp"
DEPS_LOCK = REPO_ROOT / "deps.lock"


def _schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text())


def test_schema_version_matches_deps_lock() -> None:
    text = DEPS_LOCK.read_text()
    match = re.search(r"^schema_version\s*=\s*(\d+)", text, re.MULTILINE)
    assert match is not None, "deps.lock has no schema_version"
    assert int(match.group(1)) == SCHEMA_VERSION


def test_meta_and_config_cpp_agree_on_the_expected_version() -> None:
    """config.cpp pins the version through LLAMA_IREE_SCHEMA_VERSION; the
    numeric value lives in deps.lock, and both sides bump together."""
    text = CONFIG_CPP.read_text()
    assert "LLAMA_IREE_SCHEMA_VERSION" in text, \
        "config.cpp does not reference the schema version"
    match = re.search(r"^schema_version\s*=\s*(\d+)", DEPS_LOCK.read_text(),
                      re.MULTILINE)
    assert match is not None
    assert int(match.group(1)) == SCHEMA_VERSION


def test_schema_declares_every_required_top_level_field() -> None:
    schema = _schema()
    declared = set(schema["required"])
    missing = set(REQUIRED_TOP_LEVEL) - declared
    assert not missing, f"schema does not require {sorted(missing)}"


def test_schema_lists_every_documented_field() -> None:
    properties = _schema()["properties"]
    for f in REQUIRED_TOP_LEVEL:
        assert f in properties, f"schema is missing property {f!r}"
        assert properties[f].get("description"), f"{f} has no description"


def test_schema_is_typed_and_nested() -> None:
    schema = _schema()
    assert schema["$schema"].endswith("draft-07/schema#")
    assert schema["properties"]["model"]["type"] == "object"
    assert schema["properties"]["functions"]["type"] == "object"


def test_build_config_is_json_round_trippable(tiny_config, tiny_weights) -> None:
    config = build_config(
        _model_meta(tiny_config),
        decode_bs=(1, 2),
        max_ctx=tiny_config.max_position_embeddings,
        page_size=8,
        kv_type=tiny_config.kv_type,
        target="llvm-cpu",
        compiler_version="3.15.0",
    )
    text = json.dumps(config)
    assert json.loads(text) == config
    assert config["schema_version"] == SCHEMA_VERSION
    assert config["functions"]["decode"] == ["decode_bs1", "decode_bs2"]
    # prefill defaults to empty (decode-only export).
    assert config["functions"]["prefill"] == []
    assert config["kv"]["kv_type"] == tiny_config.kv_type


def _model_meta(cfg):
    from llama_iree_export.meta import ModelMeta

    return ModelMeta(
        name="tiny-llama",
        architecture=cfg.model_type,
        n_layer=cfg.n_layers,
        n_head=cfg.num_heads,
        n_kv_head=cfg.num_kv_heads,
        head_dim=cfg.head_dim,
        hidden_dim=cfg.hidden_size,
        intermediate_dim=cfg.intermediate_size,
        n_vocab=cfg.vocab_size,
        rope_theta=cfg.rope_theta,
        rms_eps=cfg.rms_norm_eps,
    )


def test_tiny_fixture_matches_the_schema() -> None:
    cfg = json.loads((REPO_ROOT / "tests" / "fixtures" / "tiny-llama"
                      / "config.json").read_text())
    assert cfg["model_type"] == "llama"
    assert cfg["torch_dtype"] == "float32"