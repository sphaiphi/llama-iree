"""Logits comparison -- the only place a tolerance is allowed."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Relative L2 tolerance for logits. Weights are bit-exact; logits are not,
# because the graph reorders reductions.
DEFAULT_RTOL = 2e-2


@dataclass
class LogitsDiff:
    relative_l2: float
    max_abs: float
    argmax_match: bool

    @property
    def ok(self) -> bool:
        return self.relative_l2 <= DEFAULT_RTOL and self.argmax_match


def relative_l2(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(b))
    if denom == 0.0:
        return float(np.linalg.norm(a))
    return float(np.linalg.norm(a - b) / denom)


def compare_logits(reference: np.ndarray, actual: np.ndarray,
                   rtol: float = DEFAULT_RTOL) -> LogitsDiff:
    """Returns the diff; raises if argmax disagrees (that is never a tolerance)."""
    reference = np.asarray(reference, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if reference.shape != actual.shape:
        raise ValueError(f"logits shape mismatch {reference.shape} != {actual.shape}")

    rl2 = relative_l2(actual, reference)
    max_abs = float(np.max(np.abs(actual - reference))) if reference.size else 0.0
    if reference.ndim > 1:
        argmax_match = bool(np.all(np.argmax(actual, axis=-1)
                                  == np.argmax(reference, axis=-1)))
    else:
        argmax_match = bool(np.argmax(actual) == np.argmax(reference))

    diff = LogitsDiff(relative_l2=rl2, max_abs=max_abs, argmax_match=argmax_match)
    if rl2 > rtol:
        raise ValueError(
            f"logits relative L2 {rl2:.4g} exceeds tolerance {rtol:.4g}"
        )
    if not diff.argmax_match:
        raise ValueError("logits argmax disagrees with the reference")
    return diff