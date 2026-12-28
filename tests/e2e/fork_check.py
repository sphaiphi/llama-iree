#!/usr/bin/env python3
"""e2e gate: does this llama.cpp build accept the --iree-* flags?

The flags only exist with the iree/main fork patches applied. On a plain
upstream checkout llama-cli/llama-server reject them, so ctest skips the
fork-dependent e2e tests (exit 77) instead of failing. Exit 0 = fork flags
present; exit 1 = upstream binary.
"""

from __future__ import annotations

import argparse
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, help="llama-cli or llama-server")
    args = parser.parse_args()

    proc = subprocess.run([args.binary, "--help"], capture_output=True, text=True)
    if "--iree-module" in proc.stdout or "--iree-module" in proc.stderr:
        return 0
    print(f"{args.binary} has no --iree-* flags (upstream build); "
          "fork patches not applied", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())