"""llm-compressor / compressed-tensors W4A16 (`pack-quantized`, symmetric).

Gotcha (AGENTS.md 6): compressed-tensors stores int4 values with a +8 offset,
so the raw nibble must have 8 subtracted before use. Only symmetric per-group
quantization is supported; anything else raises NotImplementedError rather than
being silently approximated.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .qlinear4 import QLinear4, pack_nibbles

CT_FORMAT = "pack-quantized"
CT_QUANT_TYPE = "int"


def from_compressed_tensors(
    qweight: np.ndarray,
    scale: np.ndarray,
    zero_point: np.ndarray | None,
    config: dict[str, Any],
) -> QLinear4:
    """Converts one compressed-tensors linear layer to QLinear4."""
    strategy = config.get("strategy") or {}
    if strategy.get("format") != CT_FORMAT:
        raise NotImplementedError(
            f"unsupported compressed-tensors format {strategy.get('format')!r}"
        )
    num_bits = int(strategy.get("num_bits", 4))
    if num_bits != 4:
        raise NotImplementedError(f"only 4-bit supported, got {num_bits}")

    symmetric = bool(strategy.get("symmetric", False))
    if not symmetric:
        raise NotImplementedError("asymmetric compressed-tensors is not supported")

    group_size = int(strategy.get("group_size", 128) or 0)
    if group_size <= 0:
        raise NotImplementedError("per-channel compressed-tensors is not supported")

    if zero_point is not None and np.any(zero_point != 0):
        raise NotImplementedError("compressed-tensors zero_point must be all zeros")

    # The +8 offset: stored nibble = value + 8. compressed-tensors stores one
    # value per uint16 slot in qweight ([K, N]), so subtracting 8 gives the
    # [K, N] nibble array directly -- no repacking, N is preserved.
    values = (qweight.astype(np.uint16) - 8) & 0x0F
    k, n = values.shape
    if n % group_size != 0:
        raise ValueError("N is not a multiple of group_size")
    zeros = np.zeros((k, n // group_size), dtype=np.uint8)
    return QLinear4(
        qweight=pack_nibbles(values),
        scales=scale.astype(np.float32),
        zeros=zeros,
        group_size=group_size,
    )