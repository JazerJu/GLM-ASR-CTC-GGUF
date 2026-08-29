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
from .inference import GLMASRCTCInference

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
