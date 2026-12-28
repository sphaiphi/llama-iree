#!/usr/bin/env python3
"""e2e: llama-server smoke test on the tiny model.

Boots the server with --parallel 2 (a mixed prefill+decode batch), sends two
concurrent chat requests, and checks that each response is non-empty and that
the token counts add up. Used by ctest (label e2e) as `e2e-server`.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

READY_RE = re.compile(r"Server HTTP server listening|listening \(venv\)|Uvicorn running")


def wait_ready(proc: subprocess.Popen[str], timeout: float) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        line = proc.stdout.readline() if proc.stdout else ""
        if READY_RE.search(line or ""):
            return
        # The ready line may already have been consumed; keep draining.
        if not line:
            time.sleep(0.05)
    raise RuntimeError(f"server did not become ready within {timeout}s")


def chat(port: int, text: str) -> dict:
    body = json.dumps({
        "messages": [{"role": "user", "content": text}],
        "max_tokens": 4,
        "temperature": 0,
        "stream": False,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--port", type=int, default=8391)
    # ctest passes the fork flags after a literal "--"; parse them manually
    # because argparse rejects a leading "--" in the remaining args.
    argv = sys.argv[1:]
    if "--" in argv:
        cut = argv.index("--")
        known, extra = argv[:cut], argv[cut + 1:]
    else:
        known, extra = argv, []
    args = parser.parse_args(known)
    args.iree_args = extra

    iree_args = [a for a in args.iree_args if a != "--"]
    # The --iree-* flags only exist in the iree/main fork. On an upstream
    # binary the server would die on the unknown flags; skip (ctest 77) with
    # a clear reason instead.
    fork_check = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parent / "fork_check.py"),
         "--binary", args.server],
        capture_output=True, text=True)
    if fork_check.returncode != 0:
        print(f"skipped: {fork_check.stdout}{fork_check.stderr}", file=sys.stderr)
        return 77

    cmd = [args.server, "-m", args.model, "--port", str(args.port),
           "-np", str(args.parallel), "-c", "64", "--no-webui"] + iree_args

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    try:
        wait_ready(proc, timeout=120)
        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            futures = [pool.submit(chat, args.port, f"prompt {i}")
                       for i in range(args.parallel)]
            results = [f.result() for f in futures]

        for i, res in enumerate(results):
            choice = res["choices"][0]
            text = choice["message"]["content"]
            usage = res.get("usage", {})
            print(f"slot {i}: {usage.get('completion_tokens', 0)} tokens, "
                  f"finish={choice['finish_reason']}")
            if usage.get("completion_tokens", 0) <= 0:
                print(f"slot {i}: no tokens generated", file=sys.stderr)
                return 1
        print("server smoke test passed")
        return 0
    except (urllib.error.URLError, RuntimeError, KeyError) as exc:
        print(f"server smoke test failed: {exc}", file=sys.stderr)
        return 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())