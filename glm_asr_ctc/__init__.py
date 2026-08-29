"""GLM-ASR-CTC-GGUF inference package."""

import logging
import os


def setup_logging(level: int = logging.WARNING, log_file: str = os.path.join("logs", "latest.log")):
    root_logger = logging.getLogger("glm_asr_ctc")
    root_logger.setLevel(logging.DEBUG)
    root_logger.handlers.clear()
    if log_file:
        log_dir = os.path.dirname(log_file)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
        root_logger.addHandler(handler)
    return root_logger


try:
    from rich.console import Console
    console = Console(highlight=False)
except Exception:
    console = None
logger = setup_logging()

from .hotword import CorrectionResult, PhonemeCorrector
from .hotword_simple import HotwordMatch, HotwordMatcher, load_hotwords


def __getattr__(name):
    """惰性导入 PyTorch 参考实现。

    inference.GLMASRCTCInference 是 torch 路径，只在导出/对拍时用。ONNX 部署
    （engine.GLMASREngine）不该因为它而强制依赖 torch —— 导出 ONNX 的全部意义
    就是运行时不装 2.5GB 的 PyTorch。放在这里按需加载，import 本包不再触发。
    """
    if name == "GLMASRCTCInference":
        from .inference import GLMASRCTCInference as _cls
        return _cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "GLMASRCTCInference",
    "HotwordMatch",
    "HotwordMatcher",
    "PhonemeCorrector",
    "CorrectionResult",
    "load_hotwords",
    "logger",
    "console",
    "setup_logging",
]
