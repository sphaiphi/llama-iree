"""Generate the Hugging Face tokenizer reference used by test-tokenizer-hf.

    python gen-hf-tokenizer-ref.py <hf-model-dir> -o tok_ref.json

Writes {"prompts": [...], "ids": [[...], ...]}. Token ids must match llama.cpp
exactly (AGENTS.md 4.9): no tolerance, no trimming, add_special_tokens=True.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROMPTS = [
    "Hello",
    "Hello world",
    "The quick brown fox jumps over the lazy dog.",
    "  leading and trailing spaces  ",
    "line1\nline2\nline3",
    "Unicode: héllo wörld — 你好 🦀",
    "a",
    "",
    "1234567890",
    "<special>",
    "trailing newline\n",
    "tab\tseparated\tvalues",
    "repeated " * 32,
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("-o", "--out", type=Path, required=True)
    parser.add_argument(
        "--prompts",
        type=Path,
        help="JSON list of prompts; default is the built-in set",
    )
    args = parser.parse_args(argv)

    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("transformers is not installed; skipping reference generation",
              file=sys.stderr)
        return 77

    if not args.model_dir.is_dir():
        print(f"not a directory: {args.model_dir}", file=sys.stderr)
        return 2

    prompts = PROMPTS
    if args.prompts is not None:
        prompts = json.loads(args.prompts.read_text())

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir))
    ids = [
        tokenizer(p, add_special_tokens=True)["input_ids"]
        for p in prompts
    ]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"prompts": prompts, "ids": ids}, indent=2))
    print(f"wrote {args.out} ({len(ids)} prompts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())