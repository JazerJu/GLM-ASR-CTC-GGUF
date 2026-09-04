#!/usr/bin/env python3
"""Quantize the fp32 exports: int4 (CUDA/Linux) + fp16 (DirectML/Windows iGPU).

Both variants derive from the RAW fp32 graphs in model/. The fp16 pass must
not consume 02-Optimize output: fused com.microsoft ops break
convert_float_to_float16's cast insertion and yield mixed fp16/fp32 graphs.

Cosines are informational only (seeded): random-input logit cosine is not a
meaningful quality metric for a 59k-way head. Reproduction was verified
externally — fresh int4/fp16 match the shipped HF artifacts
(JazerJu/glm-asr-ctc-bench) at cos 0.9999999 (CTC) / 1.0000000 (encoder);
quality gates (text parity, FLEURS) live in the bench-asr-ctc repo.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx

rng = np.random.default_rng(0)
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from onnxruntime.transformers.float16 import convert_float_to_float16

from export_config import EXPORT_DIR

PAIRS = [
    {"stem": "GLM-ASR-CTC-Final134k", "feed": rng.standard_normal((1, 100, 1280)).astype(np.float32),
     "input": "enc_output"},
    {"stem": "GLM-ASR-Encoder", "feed": rng.standard_normal((1, 128, 500)).astype(np.float32),
     "input": "input_features"},
]


def quant_int4(src: Path, dst: Path, block_size: int, symmetric: bool):
    quant = MatMulNBitsQuantizer(
        model=str(src), bits=4, block_size=block_size,
        is_symmetric=symmetric, op_types_to_quantize=("MatMul",),
    )
    quant.process()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.with_name(dst.name + ".data").exists():
        dst.unlink(missing_ok=True)
        dst.with_name(dst.name + ".data").unlink(missing_ok=True)
    quant.model.save_model_to_file(str(dst), use_external_data_format=True)
    size = dst.stat().st_size + (dst.with_name(dst.name + ".data").stat().st_size
                                 if dst.with_name(dst.name + ".data").exists() else 0)
    print(f"  int4 {dst.name}: {size/2**20:.1f} MiB (was {src.stat().st_size/2**20:.1f})")


def to_fp16(src: Path, dst: Path):
    ext = src.with_name(src.name + ".data")
    model = onnx.load(str(src), load_external_data=ext.exists())
    model_fp16 = convert_float_to_float16(
        model, keep_io_types=True, disable_shape_infer=ext.exists(),
        min_positive_val=1e-7, max_finite_val=65504,
        op_block_list=["LayerNormalization"],
    )
    if ext.exists():
        for t in model_fp16.graph.initializer:
            t.ClearField("external_data")
            t.data_location = onnx.TensorProto.DEFAULT
        dst.with_name(dst.name + ".data").unlink(missing_ok=True)
        onnx.save_model(
            model_fp16, str(dst), save_as_external_data=True,
            all_tensors_to_one_file=True, location=dst.name + ".data",
            convert_attribute=False,
        )
        data = dst.with_name(dst.name + ".data")
        print(f"  fp16 {dst.name}: {dst.stat().st_size/2**20:.1f} + {data.stat().st_size/2**20:.1f} MiB data")
    else:
        onnx.save(model_fp16, str(dst))
        print(f"  fp16 {dst.name}: {dst.stat().st_size/2**20:.1f} MiB")


def to_q4f16(q4: Path, dst: Path):
    """int4 权重 + fp16 激活，给显存紧的 N 卡。

    q4 是从 fp32 图量化的，MatMulNBits 的激活是 fp32，CUDA EP 上走不带 tensor core 的 fp32 GEMM，
    比 fp16 慢一倍（5070 Ti 上 Qwen encoder 21.9 vs 9.7ms，GLM 105 vs 50ms）。MatMulNBits 本身不慢
    ——单算子 A=fp16 时 2.81ms，fp16 MatMul 2.77ms。把激活和 scale 转成 fp16，速度就和 fp16 一样，
    体积约 fp16 的 1/4，帧级 CTC 输出与 q4 完全一致。DML 跑不了 MatMulNBits，那边仍用 fp16。
    """
    model = onnx.load(str(q4))
    m16 = convert_float_to_float16(
        model, keep_io_types=True,
        min_positive_val=1e-7, max_finite_val=65504,
        disable_shape_infer=True,   # 不 block LayerNormalization：和 disable_shape_infer 一起用会让 LN 的输入/权重类型不一致，CUDA 的 fp16 LN 内部本就 fp32 累加
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m16, str(dst))
    print(f"  q4f16 {dst.name}: {dst.stat().st_size/2**20:.1f} MiB")


def cosine_info(fp32: Path, variant: Path, feed, input_name: str, tag: str) -> None:
    import onnxruntime as ort

    a = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(str(variant), providers=["CPUExecutionProvider"])
    ya = a.run(None, {input_name: feed})[0].ravel().astype(np.float64)
    yb = b.run(None, {input_name: feed})[0].ravel().astype(np.float64)
    n = min(len(ya), len(yb))
    cos = float(ya[:n] @ yb[:n] / (np.linalg.norm(ya[:n]) * np.linalg.norm(yb[:n]) + 1e-12))
    print(f"  cosine[{tag}] vs fp32 = {cos:.5f} (info)")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--symmetric", action="store_true")
    p.add_argument("--skip-int4", action="store_true")
    p.add_argument("--skip-fp16", action="store_true")
    p.add_argument("--skip-gate", action="store_true")
    p.add_argument("--skip-q4f16", action="store_true")
    args = p.parse_args()

    for pair in PAIRS:
        stem = pair["stem"]
        fp32 = EXPORT_DIR / f"{stem}.fp32.onnx"
        if not fp32.exists():
            print(f"skip missing {fp32.name}")
            continue
        print(stem)
        if not args.skip_int4:
            q4 = EXPORT_DIR / f"{stem}.q4.onnx"
            quant_int4(fp32, q4, args.block_size, args.symmetric)
            if not args.skip_gate:
                cosine_info(fp32, q4, pair["feed"], pair["input"], f"{stem}.q4")
        if not args.skip_fp16:
            f16 = EXPORT_DIR / f"{stem}.fp16.onnx"
            to_fp16(fp32, f16)
            if not args.skip_gate:
                cosine_info(fp32, f16, pair["feed"], pair["input"], f"{stem}.fp16")
        q4 = EXPORT_DIR / f"{stem}.q4.onnx"
        if not args.skip_q4f16 and q4.exists():
            to_q4f16(q4, EXPORT_DIR / f"{stem}.q4f16.onnx")
    return 0


if __name__ == "__main__":
    sys.exit(main())
