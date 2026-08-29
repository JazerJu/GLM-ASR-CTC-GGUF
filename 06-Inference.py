#!/usr/bin/env python3
"""GLM-ASR-CTC-GGUF full pipeline demo: audio -> CTC -> hotword -> GGUF LLM -> SRT."""

import os

from glm_asr_ctc.engine import ASREngineConfig, GLMASREngine
from glm_asr_ctc.hotword_simple import load_hotwords


# Keep runtime offline and point llama.cpp at the Linux shared libraries.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ["LD_LIBRARY_PATH"] = ":".join(
    p
    for p in [
        "/data/模型训练/GlmAsr-Ctc训练/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib",
        "/usr/local/cuda-12.8/lib64",
        "/data/推理框架/llama.cpp/build/bin",
        os.environ.get("LD_LIBRARY_PATH", ""),
    ]
    if p
)


audio_file = os.environ.get("AUDIO_FILE", "input.mp3")
language = None
context = os.environ.get("CONTEXT", "这是1004期睡前消息节目，主持人叫督工，助理叫静静")
enable_ctc = True
verbose = True
json_output = False

ctc_variant = os.environ.get("CTC_VARIANT", "warmup").lower()
valid = {"warmup", "warmup_int4", "warmup_bpe", "warmup_bpe_18000", "step50000", "best", "phase2"}
if ctc_variant not in valid:
    raise SystemExit(f"CTC_VARIANT must be one of {sorted(valid)}, got {ctc_variant!r}")

model_dir = "./model"
if ctc_variant == "phase2":
    ctc_onnx_path = f"{model_dir}/GLM-ASR-CTC-Phase2.fp32.onnx"
    tokens_path = f"{model_dir}/tokens-phase2.txt"
    ctc_blank_id = 59263
    srt_out = "input-phase2.srt"
elif ctc_variant == "warmup_bpe":
    ctc_onnx_path = f"{model_dir}/GLM-ASR-CTC-WarmupBPE.fp32.onnx"
    tokens_path = f"{model_dir}/tokens-phase2.txt"
    ctc_blank_id = 59263
    srt_out = "input-warmup_bpe.srt"
elif ctc_variant == "warmup_bpe_18000":
    ctc_onnx_path = f"{model_dir}/GLM-ASR-CTC-Step18000.fp32.onnx"
    tokens_path = f"{model_dir}/tokens-phase2.txt"
    ctc_blank_id = 59263
    srt_out = "input-warmup_bpe_18000.srt"
elif ctc_variant == "step50000":
    ctc_onnx_path = f"{model_dir}/GLM-ASR-CTC-Final134k.fp32.onnx"
    tokens_path = f"{model_dir}/tokens-phase2.txt"
    ctc_blank_id = 59263
    srt_out = "input-final134k.srt"
elif ctc_variant == "best":
    ctc_onnx_path = f"{model_dir}/GLM-ASR-CTC-BestHead.fp32.onnx"
    tokens_path = f"{model_dir}/tokens.txt"
    ctc_blank_id = 0
    srt_out = "input-best.srt"
elif ctc_variant == "warmup_int4":
    ctc_onnx_path = f"{model_dir}/GLM-ASR-CTC-Warmup.q4.onnx"
    tokens_path = f"{model_dir}/tokens.txt"
    ctc_blank_id = None
    srt_out = "input-warmup_int4.srt"
else:
    ctc_onnx_path = f"{model_dir}/GLM-ASR-CTC-Warmup.fp32.onnx"
    tokens_path = f"{model_dir}/tokens.txt"
    ctc_blank_id = None
    srt_out = "input.srt"
decoder_gguf_path = f"{model_dir}/GLM-ASR-Nano-Decoder.q5_k_m.gguf"
hotwords_path = "./hot.txt"
model_id = "/data/.cache/huggingface/hub/models--zai-org--GLM-ASR-Nano-2512/snapshots/61ba4e0b3309b6656edea3e93e419f7bd5c61957"

print(f"[CTC variant] {ctc_variant}  ->  {ctc_onnx_path}")
print(f"[CTC variant] tokens: {tokens_path}  srt: {srt_out}")


def main():
    print("=" * 70)
    print("GLM-ASR-CTC-GGUF 语音识别")
    print("=" * 70)

    hotwords = load_hotwords(hotwords_path)

    config = ASREngineConfig(
        model_id=model_id,
        encoder_onnx_path=f"{model_dir}/GLM-ASR-Encoder.q4.onnx",
        projector_onnx_path=f"{model_dir}/GLM-ASR-Projector.fp16.onnx",
        ctc_onnx_path=ctc_onnx_path,
        decoder_gguf_path=decoder_gguf_path,
        tokens_path=tokens_path,
        hotwords=hotwords,
        similar_threshold=0.72,
        max_hotwords=10,
        enable_ctc=enable_ctc,
        onnx_provider="CPU",
        llm_use_gpu=False,
        n_ctx=4096,
        verbose=verbose,
        ctc_blank_id=ctc_blank_id,
        aligner=os.environ.get("ALIGNER", "nw"),
    )
    engine = GLMASREngine(config)

    llm_temp = float(os.environ.get("LLM_TEMP", "0.4"))

    try:
        print("\n预跑一遍，分配内存......\n")
        engine.transcribe(
            audio_file,
            language=language,
            context=context,
            verbose=False,
            duration=5.0,
            srt=False,
            temperature=llm_temp,
        )

        result = engine.transcribe(
            audio_file,
            language=language,
            context=context,
            verbose=verbose,
            segment_size=28.0,
            overlap=2.0,
            start_second=0.0,
            duration=60.0,
            srt=True,
            temperature=llm_temp,
        )

        print("\n--- CTC first-pass transcription ---")
        print(result.ctc_text if result.ctc_text else "<empty>")
        print("\n--- Hotwords ---")
        print(", ".join(result.hotwords) if result.hotwords else "<none>")
        print("\n--- LLM corrected transcription ---")
        print(result.text if result.text else "<empty>")

        if json_output:
            import json
            print(json.dumps(result, default=lambda x: getattr(x, "__dict__", str(x)), ensure_ascii=False, indent=2))
    finally:
        engine.cleanup()

    default_srt = os.path.splitext(audio_file)[0] + ".srt"
    if srt_out != default_srt and os.path.exists(default_srt):
        if os.path.exists(srt_out):
            os.remove(srt_out)
        os.rename(default_srt, srt_out)
        print(f"[CTC variant] renamed SRT: {default_srt} -> {srt_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
