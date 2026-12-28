"""IRPA writer / reader round-trip and parameter renaming."""

from __future__ import annotations

import numpy as np
import pytest

from llama_iree_export.params import (
    ParamSpec,
    read_irpa,
    rename_tied_lm_head,
    write_irpa,
)


def _entries():
    return [
        (ParamSpec("model.embed_tokens.weight", "F32", [4, 3]),
         np.arange(12, dtype=np.float32).reshape(4, 3)),
        (ParamSpec("blocks.0.attn_q.weight", "BF16", [3, 4]),
         np.arange(12, dtype=np.uint16).reshape(3, 4)),
    ]


def test_round_trip(tmp_path) -> None:
    entries = _entries()
    path = tmp_path / "model.irpa"
    total = write_irpa(path, entries)

    assert total == path.stat().st_size
    out = read_irpa(path)
    assert sorted(out) == ["blocks.0.attn_q.weight", "model.embed_tokens.weight"]
    np.testing.assert_array_equal(out["model.embed_tokens.weight"], entries[0][1])
    np.testing.assert_array_equal(out["blocks.0.attn_q.weight"], entries[1][1])


def test_empty_artifact(tmp_path) -> None:
    path = tmp_path / "empty.irpa"
    write_irpa(path, [])
    assert read_irpa(path) == {}


def test_rename_tied_lm_head(tmp_path) -> None:
    """lm_head.weight may be absent: serve it from the embedding (AGENTS.md 6)."""
    entries = _entries()
    renamed = rename_tied_lm_head(entries)
    names = {spec.name for spec, _ in renamed}
    assert "lm_head.weight" in names
    # The embedding bytes are shared, not copied.
    emb = dict((s.name, b) for s, b in renamed)["lm_head.weight"]
    np.testing.assert_array_equal(emb, entries[0][1])


def test_rename_skipped_when_present() -> None:
    entries = _entries() + [(ParamSpec("lm_head.weight", "F32", [3, 4]),
                             np.zeros(12, np.float32))]
    names = {spec.name for spec, _ in rename_tied_lm_head(entries)}
    assert sorted(names) == ["blocks.0.attn_q.weight", "lm_head.weight",
                             "model.embed_tokens.weight"]


def test_bad_magic(tmp_path) -> None:
    path = tmp_path / "bad.irpa"
    path.write_bytes(b"\x00" * 64)
    with pytest.raises(ValueError):
        read_irpa(path)