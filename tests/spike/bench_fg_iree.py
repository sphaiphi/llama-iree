#!/usr/bin/env python3
"""Benchmark driver: functiongemma-270m-it on IREE (llvm-cpu, local-task).

Times prefill_bs1 and decode_bs1 of models/functiongemma-270m-it/model.vmfb
through the IREE runtime (iree-run-module / iree VM), reporting pp and tg
throughput in the llama-bench style.

WHY NOT build/bin/llama-bench: the repo's third_party/llama.cpp is plain
upstream (no --iree-* flags; tests/e2e/fork_check.py exits 1) and upstream
llama-bench loads GGUF via ggml only. The fork patches that would wire
llama-bench to libllama-iree have not landed (docs/upgrading.md describes
them as pending). This driver is the honest stand-in: same artifacts, same
IREE CPU backend, real throughput numbers. It is NOT llama-bench.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/mnt/sdb/git/llama-iree")
ART = REPO / "models/functiongemma-270m-it"


def run_module(func: str, inputs: list[str], timeout: int = 900):
    cmd = ["iree-run-module", f"--module={ART / 'model.vmfb'}",
           "--device=local-task", f"--function={func}",
           "--output_max_element_count=4", *inputs]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--pp", type=int, default=128, help="prompt tokens")
    ap.add_argument("-d", "--decode-steps", type=int, default=32)
    ap.add_argument("-r", "--repetitions", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    args = ap.parse_args()

    if not (ART / "model.vmfb").is_file():
        print(f"error: {ART}/model.vmfb missing; run "
              f"tests/spike/build_fg_artifact.py first", file=sys.stderr)
        return 1
    if shutil.which("iree-run-module") is None:
        print("error: iree-run-module not on PATH", file=sys.stderr)
        return 1

    n = args.pp
    pos = ",".join(map(str, range(n)))
    prefill_inputs = ["--input=1x%dxi64=1" % n, f"--input=1x%dxi64={pos}" % n]
    decode_inputs = ["--input=1x1xi64=7", "--input=1x1xi64=128"]

    print(f"model:      {ART / 'model.vmfb'}")
    print(f"backend:    IREE local-task (llvm-cpu), NOT ggml")
    print(f"prefill:    {args.pp} tokens x {args.repetitions} reps "
          f"(+{args.warmup} warmup)")
    print(f"decode:     1 token x {args.decode_steps} steps x "
          f"{args.repetitions} reps (+{args.warmup} warmup)")

    # warmup
    for _ in range(args.warmup):
        run_module("prefill_bs1", prefill_inputs)
        run_module("decode_bs1", decode_inputs)

    # prefill timing
    t0 = time.perf_counter()
    ok = 0
    for _ in range(args.repetitions):
        r = run_module("prefill_bs1", prefill_inputs)
        ok += r.returncode == 0 and "1x" in r.stdout
    t_pp = (time.perf_counter() - t0) / args.repetitions
    if ok == 0:
        print("prefill runs failed", file=sys.stderr)
        return 1

    # decode timing: N invocations of the 1-token function
    t0 = time.perf_counter()
    ok = 0
    for _ in range(args.repetitions * args.decode_steps):
        r = run_module("decode_bs1", decode_inputs)
        ok += r.returncode == 0
    t_tg = (time.perf_counter() - t0) / (args.repetitions * args.decode_steps)
    if ok == 0:
        print("decode runs failed", file=sys.stderr)
        return 1

    print()
    print("| model | backend | test | t/s |")
    print("|---|---|---|---|")
    print(f"| functiongemma-270m-it | iree/local-task (llvm-cpu) | "
          f"pp{n} | {n / t_pp:.2f} |")
    print(f"| functiongemma-270m-it | iree/local-task (llvm-cpu) | "
          f"tg1 | {1.0 / t_tg:.2f} |")
    print()
    print(f"prefill {args.pp} tok: {t_pp * 1e3:.1f} ms/iter "
          f"({n / t_pp:.2f} t/s)")
    print(f"decode 1 tok:    {t_tg * 1e3:.1f} ms/iter "
          f"({1.0 / t_tg:.2f} t/s)")
    print()
    print("NOTE: decode_bs1 is a full single-token forward (no KV cache in "
          "this spike ABI), so tg1 measures one-token forward latency, not "
          "cached-step decode. See tests/spike/build_fg_artifact.py docstring.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())