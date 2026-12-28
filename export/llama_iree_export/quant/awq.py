"""AWQ -> QLinear4.

Gotcha (AGENTS.md 6): AWQ packs columns as [0,2,4,6,1,3,5,7]; undo it with
[0,4,1,5,2,6,3,7] before writing the standard layout.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .qlinear4 import QLinear4, pack_nibbles, undo_awq_permutation


def from_awq(
    qweight: np.ndarray,
    qzeros: np.ndarray,
    scales: np.ndarray,
    config: dict[str, Any],
) -> QLinear4:
    bits = int(config.get("bits", 4))
    if bits != 4:
        raise NotImplementedError(f"only 4-bit AWQ supported, got {bits}")
    group_size = int(config.get("group_size", 128))

    # AWQ/GPTQ v1 layout: qweight [N, K/8] uint32; unpack -> [N, K], transpose.
    w = _unpack(qweight, bits).T  # [K, N]
    w = undo_awq_permutation(w, group_size)

    z = (_unpack(qzeros, bits) + 1).T  # AWQ zeros are zero - 1
    s = scales.T.astype(np.float32)

    return QLinear4(
        qweight=pack_nibbles(w), scales=s, zeros=z.astype(np.uint8),
        group_size=group_size,
    )


def _unpack(q: np.ndarray, bits: int) -> np.ndarray:
    """[N, K / (32//bits)] uint32 -> [N, K] uint16 (same packing as GPTQ)."""
    if bits != 4:
        raise NotImplementedError(f"only 4-bit unpack supported, got {bits}")
    n, words = q.shape
    out = np.empty((n, words * 8), dtype=np.uint16)
    for j in range(8):
        out[:, j::8] = (q >> (4 * j)).astype(np.uint16) & 0x0F
    return out