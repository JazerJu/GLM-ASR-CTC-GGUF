#!/usr/bin/env python3
"""ORT transformer fusion on fp32 ONNX (Fun-ASR-GGUF 02, for DML/Windows).

Writes *.opt.fp32.onnx next to the input. Does not overwrite the Linux CUDA
fp32 source. Skip encoder if fusion fails the optional cosine gate.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.transformers.optimizer import optimize_model


def optimize_one(src: Path, dst: Path, opt_level: int) -> None:
    print(f"optimize {src.name} -> {dst.name}")
    opt = optimize_model(
        str(src),
        model_type="bert",
        num_heads=0,
        hidden_size=0,
        opt_level=opt_level,
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    opt.save_model_to_file(str(dst))
    model = onnx.load(str(dst), load_external_data=False)
    domain_ops = defaultdict(set)
    for node in model.graph.node:
        domain_ops[node.domain or "ai.onnx"].add(node.op_type)
    print(f"  nodes={len(model.graph.node)} size={dst.stat().st_size/2**20:.1f} MiB")
    for domain, ops in sorted(domain_ops.items()):
        print(f"  [{domain}] {', '.join(sorted(ops)[:12])}")


def cosine_gate(fp32: Path, opt: Path, input_name: str, shape) -> bool:
    import onnxruntime as ort

    a = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(str(opt), providers=["CPUExecutionProvider"])
    x = np.random.randn(*shape).astype(np.float32)
    ya = a.run(None, {input_name: x})[0].ravel()
    yb = b.run(None, {input_name: x})[0].ravel()
    cos = float(ya @ yb / (np.linalg.norm(ya) * np.linalg.norm(yb) + 1e-12))
    print(f"  cosine fp32 vs opt = {cos:.7f}")
    return cos >= 0.999


def main() -> int:
    here = Path(__file__).resolve().parent / "model"
    p = argparse.ArgumentParser()
    p.add_argument("--opt-level", type=int, default=1)
    p.add_argument("--skip-gate", action="store_true")
    args = p.parse_args()

    jobs = [
        (here / "GLM-ASR-CTC-Final134k.fp32.onnx", here / "GLM-ASR-CTC-Final134k.opt.fp32.onnx",
         "enc_output", (1, 100, 1280)),
        (here / "GLM-ASR-Encoder.fp32.onnx", here / "GLM-ASR-Encoder.opt.fp32.onnx",
         "input_features", (1, 128, 500)),
    ]
    ok = True
    for src, dst, iname, shape in jobs:
        if not src.exists():
            print(f"skip missing {src.name}")
            continue
        try:
            optimize_one(src, dst, args.opt_level)
        except Exception as e:
            print(f"FAIL optimize {src.name}: {e}")
            ok = False
            continue
        if args.skip_gate:
            continue
        try:
            if not cosine_gate(src, dst, iname, shape):
                print(f"FAIL gate {src.name}, keeping unoptimized fp32 for Linux int4")
                dst.unlink(missing_ok=True)
                ok = False
        except Exception as e:
            print(f"WARN gate {src.name}: {e}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
