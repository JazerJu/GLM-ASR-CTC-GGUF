#!/usr/bin/env python3
"""Quantize a CTC decoder ONNX to int4 (MatMulNBits, weight-only)."""

import argparse
import sys
from pathlib import Path

import onnx
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True, help="fp32 CTC ONNX")
    p.add_argument("--output", type=Path, required=True, help="int4 CTC ONNX output")
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--symmetric", action="store_true",
                   help="Use symmetric quantization (default asymmetric).")
    args = p.parse_args()

    if not args.input.exists():
        print(f"input not found: {args.input}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(f"[Step 01c] Quantizing CTC ONNX to int4...")
    print(f"  input:  {args.input} ({args.input.stat().st_size / 1024 / 1024:.1f} MiB)")
    print(f"  output: {args.output}")
    print(f"  config: bits=4 block_size={args.block_size} symmetric={args.symmetric}")

    quant = MatMulNBitsQuantizer(
        model=str(args.input),
        bits=4,
        block_size=args.block_size,
        is_symmetric=args.symmetric,
        op_types_to_quantize=("MatMul",),
    )
    quant.process()

    quant.model.save_model_to_file(str(args.output))

    out_size = args.output.stat().st_size / 1024 / 1024
    in_size = args.input.stat().st_size / 1024 / 1024
    print(f"OK quantized: {args.output} ({out_size:.1f} MiB, was {in_size:.1f} MiB, ratio {out_size/in_size:.2%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
