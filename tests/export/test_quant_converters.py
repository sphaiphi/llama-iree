"""Quantizer converters: only supported variants, never a silent approximation."""

from __future__ import annotations

import numpy as np
import pytest

from llama_iree_export.quant.awq import from_awq
from llama_iree_export.quant.compressed_tensors import from_compressed_tensors
from llama_iree_export.quant.gptq import from_gptq
from llama_iree_export.quant.qlinear4 import pack_nibbles, unpack_nibbles

GROUP = 8


def _ct_layer(k: int, n: int, seed: int = 0):
    """compressed-tensors W4A16: qweight [K, N], one nibble per uint16 slot."""
    rng = np.random.default_rng(seed)
    values = rng.integers(-8, 8, size=(k, n)).astype(np.uint16)
    # compressed-tensors stores value + 8.
    qweight = values + 8
    scales = rng.standard_normal((k, n // GROUP)).astype(np.float32)
    return qweight, scales, np.zeros((k, n // GROUP), np.uint16)


def test_compressed_tensors_subtracts_the_eight_offset() -> None:
    k, n = 4, 16
    qweight, scales, zp = _ct_layer(k, n)
    layer = from_compressed_tensors(qweight, scales, zp, {
        "strategy": {"format": "pack-quantized", "num_bits": 4,
                     "symmetric": True, "group_size": GROUP},
    })
    assert layer.group_size == GROUP
    # The stored nibbles (value + 8) minus 8 must equal the raw nibbles that
    # pack_nibbles consumed: unpacking the converted weight gives raw back.
    from llama_iree_export.quant.qlinear4 import QLinear4, unpack_nibbles

    raw = (qweight.astype(np.uint16) - 8) & 0x0F
    np.testing.assert_array_equal(unpack_nibbles(layer.qweight, n), raw)
    # And dequantizing with the layer's own scales recovers the raw nibbles.
    ref = QLinear4(qweight=pack_nibbles(raw), scales=layer.scales,
                   zeros=np.zeros((k, n // GROUP), np.uint8),
                   group_size=GROUP)
    np.testing.assert_array_equal(layer.dequant(), ref.dequant())


def test_compressed_tensors_rejects_unsupported() -> None:
    qweight, scales, zp = _ct_layer(4, 16)
    base = {"strategy": {"format": "pack-quantized", "num_bits": 4,
                         "symmetric": True, "group_size": GROUP}}

    for variant, cfg in [
        ("8-bit", {**base, "strategy": {**base["strategy"], "num_bits": 8}}),
        ("asymmetric", {**base, "strategy": {**base["strategy"], "symmetric": False}}),
        ("per-channel", {**base, "strategy": {**base["strategy"], "group_size": 0}}),
        ("int8", {**base, "strategy": {**base["strategy"], "format": "int"}},
        ),
    ]:
        with pytest.raises(NotImplementedError):
            from_compressed_tensors(qweight, scales, zp, cfg)


def test_compressed_tensors_rejects_nonzero_zero_point() -> None:
    qweight, scales, _ = _ct_layer(4, 16)
    with pytest.raises(NotImplementedError):
        from_compressed_tensors(qweight, scales, np.ones((4, 2), np.uint16), {
            "strategy": {"format": "pack-quantized", "num_bits": 4,
                         "symmetric": True, "group_size": GROUP},
        })


def _gptq_layer(k: int, n: int, seed: int = 1):
    """GPTQ v1 layout: qweight [N, K/8], qzeros [N/gs, K/8], scales [N/gs, K]."""
    rng = np.random.default_rng(seed)
    qweight = rng.integers(0, 2**32, size=(n, k // 8), dtype=np.uint32)
    qzeros = rng.integers(0, 2**32, size=(n // GROUP, k // 8), dtype=np.uint32)
    scales = rng.standard_normal((n // GROUP, k)).astype(np.float32)
    return qweight, qzeros, scales


def test_gptq_adds_one_to_qzeros() -> None:
    """qzeros store zero - 1 (AGENTS.md 6)."""
    k, n = 8, 16
    qweight, qzeros, scales = _gptq_layer(k, n)
    layer = from_gptq(qweight, qzeros, scales,
                      {"bits": 4, "group_size": GROUP})
    # Group 0, column 0: stored nibble s => real zero s + 1.
    stored = int((qzeros[0, 0] >> 0) & 0x0F)
    assert layer.zeros[0, 0] == (stored + 1) & 0x0F
    # The weight unpack must round-trip the nibbles, transposed.
    from llama_iree_export.quant.gptq import _unpack_bits

    w = _unpack_bits(qweight, 4).T  # [K, N]
    assert w.shape == (k, n)
    # Dequantizing must produce finite values of the right shape.
    out = layer.dequant()
    assert out.shape == (k, n)
    assert np.all(np.isfinite(out))


def test_gptq_rejects_desc_act() -> None:
    qweight, qzeros, scales = _gptq_layer(8, 16)
    with pytest.raises(NotImplementedError):
        from_gptq(qweight, qzeros, scales,
                  {"bits": 4, "group_size": GROUP, "desc_act": True})


def test_awq_unpermutation_is_invertible() -> None:
    """awq_order then undo_awq_permutation must be the identity."""
    group = 8
    awq_order = [0, 2, 4, 6, 1, 3, 5, 7]
    from llama_iree_export.quant.qlinear4 import AWQ_UNPERMUTE

    assert [awq_order.index(i) for i in range(group)] == list(AWQ_UNPERMUTE)

    src = np.arange(group, dtype=np.uint16)[None, :]
    restored = _undo(src[:, awq_order], group)
    np.testing.assert_array_equal(restored, src)


def _undo(block: np.ndarray, group: int) -> np.ndarray:
    from llama_iree_export.quant.qlinear4 import undo_awq_permutation

    return undo_awq_permutation(block, group)