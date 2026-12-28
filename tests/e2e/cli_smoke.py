#!/usr/bin/env python3
"""e2e wrapper: run llama-cli with the --iree-* flags, or skip (exit 77).

The --iree-* flags only exist in the iree/main fork. On an upstream binary
llama-cli rejects them outright; ctest then skips instead of failing, so the
suite stays green until the fork patches land.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, help="llama-cli path")
    # ctest passes the llama-cli args after a literal "--"; split manually
    # because argparse rejects a leading "--" in REMAINDER position.
    argv = sys.argv[1:]
    if "--" in argv:
        cut = argv.index("--")
        known, extra = argv[:cut], argv[cut + 1:]
    else:
        known, extra = argv, []
    args = parser.parse_args(known)
    cli_args = extra
    fork_check = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parent / "fork_check.py"),
         "--binary", args.binary],
        capture_output=True, text=True)
    if fork_check.returncode != 0:
        print(f"skipped: {fork_check.stdout}{fork_check.stderr}", file=sys.stderr)
        return 77

    return subprocess.run([args.binary] + cli_args).returncode


if __name__ == "__main__":
    raise SystemExit(main())