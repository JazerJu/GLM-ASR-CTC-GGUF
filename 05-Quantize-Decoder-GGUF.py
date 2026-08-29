#!/usr/bin/env python3
"""第 5 步：用 llama-quantize 把 fp16 GGUF 量化到 q5_k_m。

q5_k_m 与 Fun-ASR、Qwen3-ASR 两条链路同一量化档，便于三方横向比较。
q4_k_m 也可以（体积再小 14%），改 QUANT_TYPE 即可。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from export_config import DECODER_GGUF_FP16, DECODER_GGUF_Q5, LLAMA_QUANTIZE

QUANT_TYPE = "q5_k_m"


def main() -> int:
    if not DECODER_GGUF_FP16.exists():
        print(f"先跑 04-Export-Decoder-GGUF-FP16.py（缺 {DECODER_GGUF_FP16.name}）",
              file=sys.stderr)
        return 1
    if not LLAMA_QUANTIZE.exists():
        print(f"找不到 llama-quantize: {LLAMA_QUANTIZE}\n"
              f"Windows 上是 llama-quantize.exe；设 LLAMA_CPP_DIR 指向 llama.cpp",
              file=sys.stderr)
        return 1

    subprocess.run([str(LLAMA_QUANTIZE), str(DECODER_GGUF_FP16),
                    str(DECODER_GGUF_Q5), QUANT_TYPE], check=True)
    a = DECODER_GGUF_FP16.stat().st_size / 2**20
    b = DECODER_GGUF_Q5.stat().st_size / 2**20
    print(f"DONE: {DECODER_GGUF_Q5.name} ({b:.0f} MiB，fp16 是 {a:.0f} MiB，压到 {b/a:.0%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
