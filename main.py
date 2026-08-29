#!/usr/bin/env python3
"""GLM-ASR-CTC-GGUF transcription CLI: any audio (any format ffmpeg reads), full pipeline.

Pipeline: mel -> encoder -> CTC first-pass -> hotword DP -> LLM correct -> word timestamps.

Examples:
    python main.py input.mp3
    python main.py clip.wav --aligner viterbi --temp 0 --srt out.srt
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["LD_LIBRARY_PATH"] = ":".join(
    p
    for p in [
        "/data/模型训练/GlmAsr-Ctc训练/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib",
        "/data/模型训练/GlmAsr-Ctc训练/.venv/lib/python3.12/site-packages/nvidia/cu13/lib",
        "/usr/local/cuda-12.8/lib64",
        "/data/推理框架/llama.cpp/build/bin",
        os.environ.get("LD_LIBRARY_PATH", ""),
    ]
    if p
)
sys.path.insert(0, str(BASE))

from glm_asr_ctc.engine import ASREngineConfig, GLMASREngine
from glm_asr_ctc.hotword_simple import load_hotwords


def to_wav16k(src: Path, tmpdir: Path) -> Path:
    dst = tmpdir / "input16k.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(src), "-ar", "16000", "-ac", "1", str(dst)],
        check=True, capture_output=True,
    )
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", help="input audio/video file, any format ffmpeg reads")
    ap.add_argument("--srt", default=None, help="write word-timestamped SRT to this path")
    ap.add_argument("--aligner", default="nw", choices=["nw", "viterbi"],
                    help="nw: char-level standard (default); viterbi: probability-space forced align")
    ap.add_argument("--temp", type=float, default=0.0, help="LLM sampling temperature (0 = greedy)")
    ap.add_argument("--context", default="", help="context hint for the LLM decoder")
    ap.add_argument("--cpu", action="store_true", help="run ONNX encoder/CTC on CPU")
    ap.add_argument("--llm-cpu", action="store_true", help="run llama.cpp decoder on CPU (much slower)")
    ap.add_argument("--int4", action="store_true", help="int4 CTC head instead of fp32")
    args = ap.parse_args()

    src = Path(args.audio).expanduser()
    if not src.exists():
        raise SystemExit(f"input not found: {src}")

    ctc = "GLM-ASR-CTC-Final134k.q4.onnx" if args.int4 else "GLM-ASR-CTC-Final134k.fp32.onnx"
    hot = BASE / "hot.txt"
    config = ASREngineConfig(
        model_id="/data/.cache/huggingface/hub/models--zai-org--GLM-ASR-Nano-2512/snapshots/61ba4e0b3309b6656edea3e93e419f7bd5c61957",
        encoder_onnx_path=str(BASE / "model/GLM-ASR-Encoder.q4.onnx"),
        projector_onnx_path=str(BASE / "model/GLM-ASR-Projector.fp16.onnx"),
        ctc_onnx_path=str(BASE / f"model/{ctc}"),
        decoder_gguf_path=str(BASE / "model/GLM-ASR-Nano-Decoder.q5_k_m.gguf"),
        tokens_path=str(BASE / "model/tokens-phase2.txt"),
        hotwords=load_hotwords(str(hot)) if hot.exists() else [],
        enable_ctc=True,
        onnx_provider="CPU" if args.cpu else "CUDA",
        llm_use_gpu=not args.llm_cpu,
        n_ctx=4096,
        verbose=False,
        ctc_blank_id=59263,
        aligner=args.aligner,
    )
    engine = GLMASREngine(config)
    try:
        with tempfile.TemporaryDirectory() as td:
            wav = to_wav16k(src, Path(td))
            t0 = time.perf_counter()
            r = engine.transcribe(
                str(wav), context=args.context, verbose=False, srt=False, temperature=args.temp
            )
            wall = time.perf_counter() - t0
    finally:
        engine.cleanup()

    print(f"[CTC first-pass] {r.ctc_text}")
    print(f"[hotwords] {', '.join(r.hotwords) if r.hotwords else '<none>'}")
    print(f"[LLM corrected] {r.text}")
    print(f"[aligner={args.aligner}] {wall:.2f}s wall")

    if args.srt:
        from glm_asr_ctc.srt_utils import generate_srt_file

        generate_srt_file(r.segments, args.srt)
        print(f"[srt] {args.srt}")


if __name__ == "__main__":
    main()
