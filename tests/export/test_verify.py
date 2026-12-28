"""Name and logits verification rules."""

from __future__ import annotations

import numpy as np
import pytest

from llama_iree_export.verify.logits import compare_logits, relative_l2
from llama_iree_export.verify.names import extract_named_params, missing_names
from llama_iree_export.verify.weights import compare_weights

MLIR = """
func.func @decode_bs1(%arg0: tensor<1x1xi32>) {
  %w = "stream.parameter.named"("model.embed_tokens.weight") {}
  %q = "stream.parameter.named"("blocks.0.attn_q.weight") {}
  %l = "stream.parameter.named"("lm_head.weight") {}
}
"""


def test_extract_named_params() -> None:
    assert extract_named_params(MLIR) == [
        "model.embed_tokens.weight", "blocks.0.attn_q.weight", "lm_head.weight",
    ]


def test_missing_names_reports_every_gap() -> None:
    graph = extract_named_params(MLIR)
    available = ["model.embed_tokens.weight"]
    missing = missing_names(graph, available)
    assert missing == ["blocks.0.attn_q.weight", "lm_head.weight"]


def test_tied_lm_head_is_allowed() -> None:
    graph = extract_named_params(MLIR)
    missing = missing_names(graph, ["model.embed_tokens.weight"], tied=True)
    assert missing == ["blocks.0.attn_q.weight"]


def test_compare_weights_is_bit_exact() -> None:
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    compare_weights(a, a.copy(), "w")

    # A one-ULP difference must fail: weights get no tolerance.
    b = a.copy()
    b[1] = np.nextafter(b[1], np.float32(3.0))
    with pytest.raises(AssertionError):
        compare_weights(a, b, "w")


def test_compare_weights_shape_mismatch() -> None:
    with pytest.raises(AssertionError):
        compare_weights(np.zeros((2, 2)), np.zeros((2, 3)), "w")


def test_relative_l2() -> None:
    ref = np.array([1.0, 0.0])
    assert relative_l2(ref, ref) == pytest.approx(0.0)
    assert relative_l2(np.array([1.0, 1.0]), ref) == pytest.approx(1.0)


def test_logits_tolerates_small_error() -> None:
    ref = np.array([[1.0, 2.0, 3.0]])
    noisy = ref + 1e-3
    diff = compare_logits(ref, noisy)
    assert diff.ok
    assert diff.argmax_match


def test_logits_rejects_argmax_flip() -> None:
    ref = np.array([[1.0, 2.0, 3.0]])
    flipped = np.array([[3.0, 2.0, 1.0]])
    with pytest.raises(ValueError):
        compare_logits(ref, flipped)


def test_logits_rejects_large_error() -> None:
    ref = np.array([[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError):
        compare_logits(ref, ref * 10.0)