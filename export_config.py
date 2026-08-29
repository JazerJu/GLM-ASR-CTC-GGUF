from pathlib import Path
import os


PROJECT_DIR = Path(__file__).resolve().parent
EXPORT_DIR = PROJECT_DIR / "model"

# GLM-ASR encoder stays in PyTorch. Only the warmup CTC decoder is exported.
MODEL_ID = "zai-org/GLM-ASR-Nano-2512"
CHECKPOINT_PATH = Path("/data/模型训练/GlmAsr-Ctc训练/checkpoints/warmup_epoch1.pt")
CHAR_VOCAB_PATH = Path("/data/模型训练/GlmAsr-Ctc训练/output/char_vocab_ko.json")

ONNX_CTC_PATH = EXPORT_DIR / "GLM-ASR-CTC-Warmup.fp32.onnx"
TOKENS_PATH = EXPORT_DIR / "tokens.txt"

TEST_AUDIO_PATH = Path("/data/推理框架/asr-onnx/Fun-ASR-GGUF/input.mp3")
HOTWORDS_PATH = PROJECT_DIR / "hot.txt"

VENV_DIR = Path("/data/模型训练/GlmAsr-Ctc训练/.venv")
CUDNN_LIB_DIR = VENV_DIR / "lib/python3.12/site-packages/nvidia/cudnn/lib"

# GLM-ASR source model (HuggingFace cache)
GLM_ASR_MODEL_DIR = Path(
    "/data/.cache/huggingface/hub/models--zai-org--GLM-ASR-Nano-2512/snapshots/"
    "61ba4e0b3309b6656edea3e93e419f7bd5c61957"
)

# llama.cpp convert script
LLAMA_CPP_DIR = Path("/data/推理框架/llama.cpp")
CONVERT_HF_TO_GGUF = LLAMA_CPP_DIR / "convert_hf_to_gguf.py"

# GGUF decoder output
DECODER_GGUF_FP16 = EXPORT_DIR / "GLM-ASR-Nano-Decoder.fp16.gguf"
DECODER_GGUF_Q8 = EXPORT_DIR / "GLM-ASR-Nano-Decoder.q8_0.gguf"
DECODER_HF_DIR = EXPORT_DIR / "GLM-ASR-Llama-Decoder"


def ensure_cudnn_path() -> None:
    """Expose the venv cuDNN libraries before torch/onnxruntime load CUDA libs."""
    cudnn = str(CUDNN_LIB_DIR)
    current = os.environ.get("LD_LIBRARY_PATH", "")
    paths = [p for p in current.split(":") if p]
    if CUDNN_LIB_DIR.exists() and cudnn not in paths:
        os.environ["LD_LIBRARY_PATH"] = cudnn + ((":" + current) if current else "")
