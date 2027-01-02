"""Model families: one Step wrapper per architecture.

AGENTS.md 5.2: add `<family>.py`, reuse the transformers submodules, take the KV
cache as explicit tensors, export prefill_bsN / decode_bsN with the Llama
signature.
"""

from .base import StepModule, TinyConfig, tiny_weights
from .llama import build as build_llama
from .llama import param_names as llama_param_names

FAMILIES = {
    "llama": {"module": "llama_iree_export.models.llama", "status": "supported"},
    # Mistral / Qwen2 share the Llama wrapper once they are wired up.
    "mistral": {"module": "llama_iree_export.models.llama", "status": "planned"},
    "qwen2": {"module": "llama_iree_export.models.llama", "status": "planned"},
}


def resolve(model_type: str):
    entry = FAMILIES.get(model_type)
    if entry is None:
        raise NotImplementedError(
            f"model_type {model_type!r} has no wrapper; see docs/adding-a-model.md"
        )
    if entry["status"] != "supported":
        raise NotImplementedError(f"model_type {model_type!r} is not supported yet")
    import importlib

    return importlib.import_module(entry["module"])


__all__ = [
    "FAMILIES",
    "StepModule",
    "TinyConfig",
    "build_llama",
    "llama_param_names",
    "resolve",
    "tiny_weights",
]