import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
EXPORT_DIR = PROJECT_DIR / "model"

MODEL_ID = "zai-org/GLM-ASR-Nano-2512"
CTC_HEAD_REPO = "JazerJu/glm-asr-ctc"

GGUF_REPO_ROOT = Path(os.environ.get("LLAMA_CPP_DIR", "/data/推理框架/llama.cpp"))
CONVERT_HF_TO_GGUF = GGUF_REPO_ROOT / "convert_hf_to_gguf.py"
DECODER_GGUF_FP16 = EXPORT_DIR / "GLM-ASR-Nano-Decoder.fp16.gguf"
DECODER_HF_DIR = EXPORT_DIR / "GLM-ASR-Llama-Decoder"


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
