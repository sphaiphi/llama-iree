"""QLinear4 dequantization must be bit-exact against a reference implementation
(AGENTS.md 4.9 / 5.1)."""

from __future__ import annotations

import numpy as np
import pytest

from llama_iree_export.quant.qlinear4 import (
    QLinear4,
    pack_nibbles,
    undo_awq_permutation,
    unpack_nibbles,
)


def reference_dequant(q: np.ndarray, scales: np.ndarray, zeros: np.ndarray,
                      group_size: int) -> np.ndarray:
    """Straightforward, deliberately slow dequantization."""
    k, half_n = q.shape
    n = half_n * 2
    out = np.zeros((k, n), dtype=np.float32)
    for i in range(k):
        for j in range(n):
            g = j // group_size
            nib = (q[i, j >> 1] >> (4 * (j & 1))) & 0x0F
            value = (nib.astype(np.int16) - zeros[i, g]).astype(np.float32)
            out[i, j] = value * scales[i, g]
    return out


@pytest.mark.parametrize("group_size", [4, 8, 16])
def test_round_trip_is_bit_exact(group_size: int) -> None:
    rng = np.random.default_rng(0)
    k, n = 8, 16
    values = rng.integers(-8, 8, size=(k, n)).astype(np.uint8)
    scales = rng.standard_normal((k, n // group_size)).astype(np.float32)
    zeros = rng.integers(0, 16, size=(k, n // group_size)).astype(np.uint8)

    q = QLinear4(qweight=pack_nibbles(values), scales=scales, zeros=zeros,
                 group_size=group_size)
    np.testing.assert_array_equal(q.dequant(), reference_dequant(
        pack_nibbles(values), scales, zeros, group_size))
    np.testing.assert_array_equal(q.dequant(), q.dequant())


def test_low_nibble_is_even_column() -> None:
    """The layout contract: low nibble = even input column (AGENTS.md 5.3)."""
    values = np.array([[0b0001, 0b0010]], dtype=np.uint8)  # col0=1, col1=2
    packed = pack_nibbles(values)
    assert packed[0, 0] == 0x21
    q = QLinear4(qweight=packed, scales=np.ones((1, 2), np.float32),
                 zeros=np.zeros((1, 2), np.uint8), group_size=1)
    assert list(q.dequant()[0]) == [1.0, 2.0]


def test_unsupported_group_size() -> None:
    with pytest.raises(NotImplementedError):
        QLinear4(qweight=np.zeros((2, 1), np.uint8),
                 scales=np.ones((2, 1), np.float32),
                 zeros=np.zeros((2, 1), np.uint8), group_size=7)


def test_awq_unpermute_order() -> None:
    """AWQ writes [0,2,4,6,1,3,5,7]; undo with [0,4,1,5,2,6,3,7]."""
    group = 8
    src = np.arange(group, dtype=np.uint16)[None, :]
    # AWQ's packing order for one group:
    awq_order = [0, 2, 4, 6, 1, 3, 5, 7]
    awq = src[:, awq_order]
    restored = undo_awq_permutation(awq, group)[0]
    np.testing.assert_array_equal(restored, src[0])