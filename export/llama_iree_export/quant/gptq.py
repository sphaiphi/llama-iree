"""GPTQ v1 -> QLinear4.

Gotchas (AGENTS.md 6):
  * `qzeros` store `zero - 1`; add 1 back.
  * `desc_act=True` is rejected outright -- the runtime has no act-order path.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .qlinear4 import QLinear4, pack_nibbles


def from_gptq(
    qweight: np.ndarray,
    qzeros: np.ndarray,
    scales: np.ndarray,
    config: dict[str, Any],
) -> QLinear4:
    if bool(config.get("desc_act", False)):
        raise NotImplementedError("GPTQ desc_act=True is not supported")

    bits = int(config.get("bits", 4))
    if bits != 4:
        raise NotImplementedError(f"only 4-bit GPTQ supported, got {bits}")
    group_size = int(config.get("group_size", 128))

    # GPTQ v1 packs 8 columns per uint32 along K: qweight [N, K/8].
    # Unpacked it is [N, K]; transpose to the standard [K, N] layout, then
    # pack two values per byte for QLinear4.
    w = _unpack_bits(qweight, bits).T  # [K, N]

    # qzeros is [N / group_size, K / 8]; values are stored as zero - 1.
    z = (_unpack_zeros(qzeros, bits) + 1).T  # -> [K, N / group_size]
    s = scales.T.astype(np.float32)         # -> [K, N / group_size]

    return QLinear4(
        qweight=pack_nibbles(w), scales=s, zeros=z.astype(np.uint8),
        group_size=group_size,
    )


def _unpack_bits(qweight: np.ndarray, bits: int) -> np.ndarray:
    """[N, K / (32//bits)] uint32 -> [N, K] uint16, column j in lane j."""
    if bits != 4:
        raise NotImplementedError(f"only 4-bit unpack supported, got {bits}")
    n, words = qweight.shape
    out = np.empty((n, words * 8), dtype=np.uint16)
    for j in range(8):
        out[:, j::8] = (qweight >> (4 * j)).astype(np.uint16) & 0x0F
    return out


def _unpack_zeros(qzeros: np.ndarray, bits: int) -> np.ndarray:
    """Same unpacking as _unpack_bits, applied to the zero table."""
    return _unpack_bits(qzeros, bits)