"""Fusion check: dequant and matmul must land in the same dispatch.

Run with `--compile-to=flow` (AGENTS.md 5.3). If the dequant ends up in its own
dispatch the int4 weights get materialized in memory and the whole point of
QLinear4 is lost, so this fails loudly instead of warning.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class FusionResult:
    dispatches: int
    fused: bool
    detail: str


def check_fusion(mlir_path: Path, strict: bool = True) -> FusionResult:
    """Inspects a Flow-level module for a dequant+matmul dispatch."""
    text = Path(mlir_path).read_text()

    dispatches = text.count("flow.dispatch.workgroups")
    has_dequant = any(tok in text for tok in ("linalg.dequant", "qlinear.dequant",
                                              "stream.dequant"))
    has_matmul = any(tok in text for tok in ("flow.ext_f32.matmul", "linalg.batch_matmul",
                                             "stream.batch_matmul"))

    # Both present in one module with no separate dequant dispatch => fused.
    fused = has_dequant and has_matmul and dispatches <= 1
    detail = (f"dispatches={dispatches} dequant={has_dequant} "
              f"matmul={has_matmul}")

    if strict and not fused:
        raise RuntimeError(
            "fusion check failed: " + detail +
            "\nre-run with --compile-to=flow; dequant must share the matmul "
            "dispatch (docs/quantization.md)"
        )
    return FusionResult(dispatches=dispatches, fused=fused, detail=detail)