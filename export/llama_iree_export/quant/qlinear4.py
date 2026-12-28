"""QLinear4: the standard int4 layout every converter must produce.

Layout (AGENTS.md 5.3, docs/quantization.md):

    qweight : uint8, 2 values per byte. Low nibble = EVEN input column,
              high nibble = ODD column. Shape [K, N/2] row-major in K.
    scales  : graph dtype (f32/bf16/f16), shape [K, N / group_size]
    zeros   : uint8 nibbles, same shape as scales

Dequantization is exactly:

    value = (q - zero) * scale

with q and zero both unsigned 4-bit. Tests must compare this against the source
library bit-exactly (AGENTS.md 4.9) -- no tolerance, no approximation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# AWQ stores columns as [0,2,4,6,1,3,5,7]; undo with this permutation.
AWQ_UNPERMUTE = np.array([0, 4, 1, 5, 2, 6, 3, 7], dtype=np.int64)


@dataclass(frozen=True)
class QLinear4:
    qweight: np.ndarray  # uint8 [K, N // 2]
    scales: np.ndarray   # [K, N // group_size]
    zeros: np.ndarray    # uint8 [K, N // group_size]
    group_size: int
    bits: int = 4

    def __post_init__(self) -> None:
        if self.bits != 4:
            raise NotImplementedError(f"only 4-bit is supported, got {self.bits}")
        # Only power-of-two group sizes are supported (8, 16, 32, 64, 128,
        # 256, ...); anything else -- 7 included -- is refused, never
        # approximated (AGENTS.md 5.4).
        if self.group_size <= 0 or self.group_size & (self.group_size - 1) != 0:
            raise NotImplementedError(
                f"unsupported group_size {self.group_size}")
        if self.qweight.dtype != np.uint8:
            raise TypeError(f"qweight must be uint8, got {self.qweight.dtype}")
        k, half_n = self.qweight.shape
        n = half_n * 2
        if n % self.group_size != 0:
            raise ValueError("N is not a multiple of group_size")
        # Scales/zeros are per (row, group); a group may span several rows'
        # worth of columns only within one row, so the group count is N // gs.
        n_groups = n // self.group_size
        if self.scales.shape != (k, n_groups):
            raise ValueError(
                f"scales shape {self.scales.shape} != expected {(k, n_groups)}"
            )
        if self.zeros.shape != self.scales.shape:
            raise ValueError("zeros and scales shapes differ")
        if self.zeros.dtype != np.uint8:
            raise TypeError(f"zeros must be uint8, got {self.zeros.dtype}")

    @property
    def k(self) -> int:
        return self.qweight.shape[0]

    @property
    def n(self) -> int:
        return self.qweight.shape[1] * 2

    def dequant(self, out_dtype=np.float32) -> np.ndarray:
        """Returns [K, N] floats. Bit-exact against the reference dequant."""
        n = self.n
        k = self.k
        gs = self.group_size

        lo = (self.qweight & 0x0F).astype(np.uint16)
        hi = (self.qweight >> 4).astype(np.uint16)
        # Interleave so column order is 0,1,2,3,...
        q = np.empty((k, n), dtype=np.uint16)
        q[:, 0::2] = lo
        q[:, 1::2] = hi

        z = self.zeros.astype(np.uint16)
        # Each zero covers group_size consecutive columns.
        z_rep = np.repeat(z, gs, axis=1)[:, :n]
        s_rep = np.repeat(self.scales.astype(out_dtype), gs, axis=1)[:, :n]

        return (q.astype(out_dtype) - z_rep.astype(out_dtype)) * s_rep


def pack_nibbles(values: np.ndarray) -> np.ndarray:
    """Packs [K, N] uint4 values into [K, N/2] uint8, low nibble = even column."""
    if values.ndim != 2:
        raise ValueError("values must be 2-D")
    k, n = values.shape
    if n % 2 != 0:
        raise ValueError("N must be even")
    v = values.astype(np.uint16) & 0x0F
    lo = v[:, 0::2]
    hi = v[:, 1::2]
    return (lo | (hi << 4)).astype(np.uint8)


def unpack_nibbles(qweight: np.ndarray, n: int | None = None) -> np.ndarray:
    """Unpacks [K, W] uint8 (two 4-bit values per byte) into [K, W*2] uint16.

    |n| is accepted for readability at call sites and must equal W*2.
    """
    k, width = qweight.shape
    if n is not None and n != width * 2:
        raise ValueError(f"n {n} != packed width*2 {width * 2}")
    out = np.empty((k, width * 2), dtype=np.uint16)
    out[:, 0::2] = qweight & 0x0F
    out[:, 1::2] = (qweight >> 4) & 0x0F
    return out


def undo_awq_permutation(values: np.ndarray, group_size: int) -> np.ndarray:
    """Applies AWQ_UNPERMUTE within each group of 8 along the last axis."""
    if values.shape[-1] % 8 != 0:
        raise ValueError("AWQ columns must be a multiple of 8")
    shape = values.shape
    flat = values.reshape(-1, shape[-1] // 8, 8)
    return np.take_along_axis(
        flat, np.broadcast_to(AWQ_UNPERMUTE, flat.shape), axis=2
    ).reshape(shape)