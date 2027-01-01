#!/usr/bin/env python3
"""In-process IREE benchmark for functiongemma-270m-it (llvm-cpu, local-task).

Loads model.vmfb once through the IREE Python runtime and times repeated
prefill_bs1 / decode_bs1 invocations, excluding process startup. Reports
pp/tg throughput llama-bench style.

This is NOT build/bin/llama-bench: the fork patches that would give
llama-bench an IREE backend have not landed (third_party/llama.cpp is plain
upstream; tests/e2e/fork_check.py exits 1) and upstream llama-bench is
ggml/GGUF-only. See the module docstring of build_fg_artifact.py for the
artifact caveats (decode_bs1 is a full single-token forward, no KV cache).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path("/mnt/sdb/git/llama-iree")
ART = REPO / "models/functiongemma-270m-it"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--pp", type=int, default=128)
    ap.add_argument("-d", "--decode-steps", type=int, default=64)
    ap.add_argument("-r", "--repetitions", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    args = ap.parse_args()

    from iree.runtime import load_vm_flatbuffer_file

    vmfb = ART / "model.vmfb"
    if not vmfb.is_file():
        print(f"error: {vmfb} missing", file=sys.stderr)
        return 1

    module = load_vm_flatbuffer_file(str(vmfb), driver="local-task")

    n = args.pp
    ids = np.ones((1, n), dtype=np.int64)
    pos = np.arange(n, dtype=np.int64).reshape(1, n)
    ids1 = np.ones((1, 1), dtype=np.int64)
    pos1 = np.ones((1, 1), dtype=np.int64)

    fn_pre = module["prefill_bs1"]
    fn_dec = module["decode_bs1"]

    # warmup
    for _ in range(args.warmup):
        fn_pre(ids, pos)
        fn_dec(ids1, pos1)

    t0 = time.perf_counter()
    for _ in range(args.repetitions):
        fn_pre(ids, pos)
    t_pp = (time.perf_counter() - t0) / args.repetitions

    t0 = time.perf_counter()
    nsteps = args.repetitions * args.decode_steps
    for _ in range(nsteps):
        fn_dec(ids1, pos1)
    t_tg = (time.perf_counter() - t0) / nsteps

    print(f"model:   {vmfb}")
    print(f"backend: IREE local-task (llvm-cpu), in-process, NOT ggml")
    print()
    print("| model | backend | test | t/s |")
    print("|---|---|---|---|")
    print(f"| functiongemma-270m-it | iree/local-task | pp{n} | "
          f"{n / t_pp:.2f} |")
    print(f"| functiongemma-270m-it | iree/local-task | tg1 | "
          f"{1.0 / t_tg:.2f} |")
    print()
    print(f"prefill {n} tok: {t_pp * 1e3:.1f} ms "
          f"({n / t_pp:.2f} t/s)")
    print(f"decode  1 tok:  {t_tg * 1e3:.1f} ms "
          f"({1.0 / t_tg:.2f} t/s)  [full single-token forward, no KV cache]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())