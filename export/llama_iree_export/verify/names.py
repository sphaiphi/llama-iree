"""Parameter name check.

Every `#stream.parameter.named` in the MLIR must exist in the IRPA
(AGENTS.md 5.2). Tied embeddings mean lm_head.weight may be absent from the
file even though the graph reads it -- that is the one allowed exception.
"""

from __future__ import annotations

import re
from typing import Iterable

NAMED_RE = re.compile(
    r"""#?stream\.parameter\.named"?\s*\(?\s*["']([^"']+)["']""")


def extract_named_params(mlir_text: str) -> list[str]:
    return NAMED_RE.findall(mlir_text)


def missing_names(graph_names: Iterable[str], irpa_names: Iterable[str],
                  tied: bool = False) -> list[str]:
    """Returns graph parameters with no backing parameter in the IRPA."""
    available = set(irpa_names)
    missing = []
    for name in graph_names:
        if name in available:
            continue
        if tied and name == "lm_head.weight":
            continue  # served by model.embed_tokens.weight
        missing.append(name)
    return sorted(missing)


def check_parameter_names(mlir_path, irpa_names: Iterable[str], tied: bool = False,
                          ) -> list[str]:
    """Raises RuntimeError listing every unsatisfied parameter name."""
    from pathlib import Path

    text = Path(mlir_path).read_text()
    missing = missing_names(extract_named_params(text), irpa_names, tied=tied)
    if missing:
        raise RuntimeError(
            "graph reads parameters that the artifact does not provide:\n  "
            + "\n  ".join(missing)
        )
    return missing