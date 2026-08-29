import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
EXPORT_DIR = PROJECT_DIR / "model"

MODEL_ID = "zai-org/GLM-ASR-Nano-2512"
CTC_HEAD_REPO = "JazerJu/glm-asr-ctc"

GGUF_REPO_ROOT = Path(os.environ.get("LLAMA_CPP_DIR", "/data/推理框架/llama.cpp"))
CONVERT_HF_TO_GGUF = GGUF_REPO_ROOT / "convert_hf_to_gguf.py"
DECODER_GGUF_FP16 = EXPORT_DIR / "GLM-ASR-Nano-Decoder.fp16.gguf"
DECODER_GGUF_Q5 = EXPORT_DIR / "GLM-ASR-Nano-Decoder.q5_k_m.gguf"
LLAMA_QUANTIZE = GGUF_REPO_ROOT / "build" / "bin" / "llama-quantize"
DECODER_HF_DIR = EXPORT_DIR / "GLM-ASR-Llama-Decoder"

# ── 运行时用的产物（glm_asr_ctc 包从这里取；d94d145 的 release cleanup 把这几个
#    删掉了，但包里还在 import，导致仓库在 import 阶段就崩）────────────────
# 注意不要照抄历史版本的值：那时指的是 warmup checkpoint 和 tokens.txt，
# 现在发布的是 Final134k 和 tokens-phase2.txt。
ONNX_ENCODER_PATH = EXPORT_DIR / "GLM-ASR-Encoder.q4.onnx"
ONNX_PROJECTOR_PATH = EXPORT_DIR / "GLM-ASR-Projector.fp16.onnx"
ONNX_CTC_PATH = EXPORT_DIR / "GLM-ASR-CTC-Final134k.q4.onnx"
TOKENS_PATH = EXPORT_DIR / "tokens-phase2.txt"
HOTWORDS_PATH = PROJECT_DIR / "hot.txt"
TEST_AUDIO_PATH = PROJECT_DIR / "input.mp3"
# 仅供 ensure_cudnn_path 兜底；机器不同就设 BENCH_CUDNN_LIB，别依赖这个默认值
VENV_DIR = Path(os.environ.get("GLM_CTC_VENV", PROJECT_DIR / ".venv"))


def resolve_snapshot(repo_id: str, env_var: str = "") -> Path:
    """Local HF snapshot dir for repo_id; env_var may point at a plain directory."""
    override = os.environ.get(env_var, "")
    if override and Path(override).exists():
        return Path(override)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id))


def glm_asr_model_dir() -> Path:
    return resolve_snapshot(MODEL_ID, "GLM_ASR_MODEL_DIR")


def ensure_cudnn_path() -> None:
    """No-op unless BENCH_CUDNN_LIB points at cuDNN libs (needed by torch CUDA)."""
    cudnn = os.environ.get("BENCH_CUDNN_LIB", "")
    current = os.environ.get("LD_LIBRARY_PATH", "")
    if cudnn and Path(cudnn).is_dir() and cudnn not in current:
        os.environ["LD_LIBRARY_PATH"] = cudnn + ((":" + current) if current else "")
