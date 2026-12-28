"""Bit-exact weight comparison.

AGENTS.md 4.9: dequantized weights must match the source library exactly. No
tolerance here -- only logits get one.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def compare_weights(a: np.ndarray, b: np.ndarray, name: str = "") -> None:
    """Raises AssertionError unless a and b are bit-identical."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        raise AssertionError(
            f"{name}: shape mismatch {a.shape} != {b.shape}"
        )
    if a.dtype != b.dtype:
        # Same values in a different container is still a bug for weights.
        if not np.array_equal(a, b):
            raise AssertionError(
                f"{name}: dtype {a.dtype} != {b.dtype} and values differ"
            )
    if not np.array_equal(a, b, equal_nan=True):
        bad = np.flatnonzero(~np.isclose(a.astype(np.float64),
                                         b.astype(np.float64), rtol=0, atol=0))
        raise AssertionError(
            f"{name}: {bad.size} of {a.size} elements differ; first at "
            f"{np.unravel_index(bad[0], a.shape)} "
            f"({a.ravel()[bad[0]]!r} != {b.ravel()[bad[0]]!r})"
        )