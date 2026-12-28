"""`llama-iree-export build ...`

    llama-iree-export build --hf ./model --target llvm-cpu --out models/m
    llama-iree-export build --tiny tests/fixtures/tiny-llama --decode-bs 1,2 --out dir
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _parse_decode_bs(value: str) -> list[int]:
    out = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        n = int(part)
        if n <= 0:
            raise argparse.ArgumentTypeError("decode batch sizes must be > 0")
        out.append(n)
    if not out:
        raise argparse.ArgumentTypeError("need at least one decode batch size")
    return sorted(out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llama-iree-export", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="export, compile, verify, package")
    src = build.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf", type=Path, help="Hugging Face model folder")
    src.add_argument("--tiny", type=Path,
                     help="tests/fixtures dir: config.json only, weights generated")
    build.add_argument("--target", default="llvm-cpu",
                       help="iree-compile target (default: llvm-cpu)")
    build.add_argument("--device", default="local-task",
                       help="runtime device recorded in llama_iree.json")
    build.add_argument("--decode-bs", type=_parse_decode_bs, default=[1, 2],
                       help="comma-separated decode batch sizes (default: 1,2)")
    build.add_argument("--prefill-bs", type=_parse_decode_bs, default=[],
                       help="comma-separated prefill batch sizes (default: none)")
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--dtype", default="float32",
                       choices=["float32", "bfloat16"])
    build.add_argument("--kv-type", default="f16",
                       choices=["f16", "q8_0", "q4_0"],
                       help="KV cache dtype recorded in llama_iree.json "
                            "(must match the module's -ctk/-ctv)")
    build.add_argument("--compile-to", default="vmfb",
                       choices=["vmfb", "flow"],
                       help="vmfb normally; flow for the fusion check")
    build.add_argument("--no-verify", action="store_true")
    build.add_argument("--no-compile", action="store_true",
                       help="emit model.mlir but skip iree-compile "
                            "(contract/name checks only)")
    build.add_argument("--jobs", type=int, default=0)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command != "build":
        return 2

    from .export import build_tiny, export_hf

    out_dir = Path(args.out)
    common = dict(target=args.target, decode_bs=tuple(args.decode_bs),
                  prefill_bs=tuple(args.prefill_bs), device=args.device,
                  kv_type=args.kv_type, compile_to=args.compile_to,
                  verify=not args.no_verify, jobs=args.jobs,
                  do_compile=not args.no_compile)

    try:
        if args.hf is not None:
            meta = export_hf(args.hf, out_dir, dtype=args.dtype, **common)
        else:
            meta = build_tiny(args.tiny, out_dir, decode_bs=tuple(args.decode_bs),
                              prefill_bs=tuple(args.prefill_bs), target=args.target,
                              device=args.device, kv_type=args.kv_type,
                              compile_to=args.compile_to, verify=not args.no_verify,
                              jobs=args.jobs, do_compile=not args.no_compile)
    except (FileNotFoundError, NotImplementedError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"wrote {out_dir} : {meta['model']['architecture']} "
          f"(decode={meta['functions']['decode']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())