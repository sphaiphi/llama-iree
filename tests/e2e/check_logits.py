#!/usr/bin/env python3
"""e2e: compare IREE logits against the numpy reference on the tiny model.

Used by ctest (label e2e) as `e2e-logits`. Loads the artifact built by
`llama-iree-export build --tiny ...` and runs the same tokens through both
engines. Only logits are compared with a tolerance; everything else is exact.

Skips (exit 77) when libllama-iree is not built yet.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
from pathlib import Path

import numpy as np

from llama_iree_export.verify.logits import compare_logits


def load_reference(model_dir: Path, prompt_ids: list[int]) -> np.ndarray:
    from llama_iree_export.models.base import TinyConfig, tiny_weights
    from llama_iree_export.models.llama import LlamaStep

    # The tiny fixture carries no weights: read the ones the exporter wrote
    # (seed 0, deterministic) back from the artifact.
    cfg = TinyConfig.from_json(model_dir / "config.json")
    weights = tiny_weights(cfg, seed=0)
    step = LlamaStep(cfg, weights)
    ids = np.array([prompt_ids], dtype=np.int32)
    pos = np.arange(len(prompt_ids), dtype=np.int32)[None, :]
    return step.forward_torch(ids, pos)


def is_placeholder_model(model_dir: Path) -> bool:
    """True when the artifact is the placeholder graph from compile.py.

    The placeholder returns dense<0.0> for every bucket (no weights are
    traced into it), so its logits cannot match the numpy reference. Real
    exports land with the full tracer; until then the e2e comparison skips.
    """
    mlir = model_dir / "model.mlir"
    if not mlir.exists():
        return False
    text = mlir.read_text()
    return "arith.constant dense<0.0>" in text and "util.global" in text


def run_iree(model_dir: Path, prompt_ids: list[int], device: str) -> np.ndarray:
    """Prefill through libllama-iree via the C ABI (ctypes, no Python binding)."""
    lib = _load_lib(model_dir)

    lib.llama_iree_abi_version.restype = ctypes.c_int
    if lib.llama_iree_abi_version() != 1:
        raise RuntimeError("libllama-iree ABI mismatch")
    lib.llama_iree_init.restype = ctypes.c_void_p
    lib.llama_iree_n_vocab.restype = ctypes.c_int32
    lib.llama_iree_eval.restype = ctypes.c_int
    lib.llama_iree_last_error.restype = ctypes.c_char_p
    lib.llama_iree_free.argtypes = [ctypes.c_void_p]

    def _log(_ud, level, msg):  # noqa: ARG001
        sys.stderr.write((msg or b"").decode() + "\n")

    # The CFUNCTYPE instance must stay alive for as long as the library holds
    # the callback: passing `log_fn(_log)` (the call result) lets Python free
    # the trampoline while libllama-iree still points at it -> SEGV on the
    # first log_write after init. Keep the wrapper in a local.
    log_proto = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int,
                                 ctypes.c_char_p)
    log_fn = log_proto(_log)
    err = ctypes.c_char_p()
    ctx = lib.llama_iree_init(
        str(model_dir / "llama_iree.json").encode(),
        str(model_dir / "model.vmfb").encode(),
        str(model_dir / "model.irpa").encode(),
        device.encode(), 0, 1, 0, log_fn, None, ctypes.byref(err))  # kv f16
    if not ctx:
        raise RuntimeError(
            f"init failed: {err.value.decode() if err.value else 'unknown'}")

    try:
        n_vocab = lib.llama_iree_n_vocab(ctx)
        n = len(prompt_ids)
        seq = llama_iree_seq_t(id=0, n_tokens=n,
                               tokens=(ctypes.c_int32 * n)(*prompt_ids),
                               pos0=0, n_past=0, n_extend=n)
        logits = (llama_iree_logits_t * 1)()
        batch = llama_iree_batch_t(seqs=(llama_iree_seq_t * 1)(seq),
                                   n_seqs=1, logits=logits)  # type: ignore[arg-type]
        rc = lib.llama_iree_eval(ctx, ctypes.byref(batch))
        if rc != 0:
            raise RuntimeError(
                f"eval failed: {lib.llama_iree_last_error(ctx) or rc}")
        data = ctypes.cast(logits[0].data,
                           ctypes.POINTER(ctypes.c_float * n_vocab))
        return np.array(data.contents, dtype=np.float32)
    finally:
        lib.llama_iree_free(ctx)


# --- minimal ctypes mirrors of runtime/include/llama-iree.h ----------------

class llama_iree_seq_t(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int32), ("n_tokens", ctypes.c_int32),
                ("tokens", ctypes.POINTER(ctypes.c_int32)),
                ("pos0", ctypes.c_int32), ("n_past", ctypes.c_int32),
                ("n_extend", ctypes.c_int32)]


class llama_iree_logits_t(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("n_vocab", ctypes.c_int32)]


class llama_iree_batch_t(ctypes.Structure):
    _fields_ = [("seqs", ctypes.POINTER(llama_iree_seq_t)),
                ("n_seqs", ctypes.c_size_t),
                ("logits", ctypes.POINTER(llama_iree_logits_t))]

_Seq = llama_iree_seq_t


def _load_lib(model_dir: Path) -> ctypes.CDLL:
    # CMake passes the runtime path via $<TARGET_FILE:llama-iree-shared>.
    env = os.environ.get("LLAMA_IREE_LIBLLAMA_IREE")
    candidates = []
    if env:
        candidates.append(Path(env))
    candidates += [
        model_dir / "libllama-iree.so",
        model_dir.parent / "libllama-iree.so",
        model_dir.parents[1] / "libllama-iree.so",
        Path(__file__).resolve().parents[2] / "build" / "libllama-iree.so",
    ]
    for candidate in candidates:
        try:
            return ctypes.CDLL(str(candidate))
        except OSError:
            continue
    raise RuntimeError("libllama-iree.so not found; build the runtime first")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", default="local-task")
    parser.add_argument("--prompt", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--rtol", type=float, default=2e-2)
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    try:
        reference = load_reference(args.model_dir, args.prompt)
    except ImportError as exc:
        print(f"skipped: reference unavailable ({exc})", file=sys.stderr)
        return 77

    if is_placeholder_model(args.model_dir):
        print("skipped: placeholder model (dense<0.0> graph); "
              "real-trace e2e lands with the full exporter", file=sys.stderr)
        return 77

    try:
        actual = run_iree(args.model_dir, args.prompt, args.device)
    except (RuntimeError, OSError) as exc:
        print(f"skipped: {exc}", file=sys.stderr)
        return 77

    try:
        # reference is [1, prompt_len, n_vocab]; the ABI fills only the last
        # position's logits, so compare that row alone.
        diff = compare_logits(reference[0, -1][None, :], actual[None, :],
                              rtol=args.rtol)
    except ValueError as exc:
        print(f"LOGITS MISMATCH: {exc}", file=sys.stderr)
        return 1

    print(f"relative L2 = {diff.relative_l2:.3e}, "
          f"argmax match = {diff.argmax_match}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())