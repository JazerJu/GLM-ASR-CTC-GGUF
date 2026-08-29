from __future__ import annotations
# pyright: reportImplicitRelativeImport=false, reportMissingTypeArgument=false, reportOptionalMemberAccess=false, reportReturnType=false

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from export_config import MODEL_ID, ONNX_CTC_PATH, TOKENS_PATH, ensure_cudnn_path

ensure_cudnn_path()

import librosa
import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModel, AutoProcessor

from .hotword_simple import HotwordMatch, HotwordMatcher, load_hotwords


@dataclass
class TranscriptionResult:
    text: str
    hotwords: List[HotwordMatch] = field(default_factory=list)
    token_ids: List[int] = field(default_factory=list)
    timings: Dict[str, float] = field(default_factory=dict)


def _load_tokens(path: str | Path) -> Dict[int, str]:
    id2token: Dict[int, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            token_part, idx_part = line.rsplit("\t", 1)
            id2token[int(idx_part)] = json.loads(token_part)
    return id2token


class GLMASRCTCInference:
    def __init__(
        self,
        model_id: str = MODEL_ID,
        ctc_onnx_path: str | Path = ONNX_CTC_PATH,
        tokens_path: str | Path = TOKENS_PATH,
        hotwords: Optional[List[str]] = None,
        onnx_provider: str = "CPU",
        device: Optional[str] = None,
    ):
        self.model_id = model_id
        self.ctc_onnx_path = Path(ctc_onnx_path)
        self.tokens_path = Path(tokens_path)
        self.hotword_matcher = HotwordMatcher(hotwords or [])
        self.id2token = _load_tokens(self.tokens_path)
        self.blank_id = 0

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.torch_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32

        self.processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
        self.feature_extractor = self.processor.feature_extractor
        self.encoder = AutoModel.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            torch_dtype=self.torch_dtype,
        ).to(self.device)
        self.encoder.eval()
        for param in self.encoder.parameters():
            param.requires_grad = False

        self.ctc_session = self._create_onnx_session(onnx_provider)
        self.ctc_input_name = self.ctc_session.get_inputs()[0].name

    def _create_onnx_session(self, provider: str) -> ort.InferenceSession:
        if not self.ctc_onnx_path.exists():
            raise FileNotFoundError(f"CTC ONNX model not found: {self.ctc_onnx_path}")

        provider = provider.upper()
        available = ort.get_available_providers()
        providers = ["CPUExecutionProvider"]
        if provider == "CUDA" and "CUDAExecutionProvider" in available:
            providers.insert(0, "CUDAExecutionProvider")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(str(self.ctc_onnx_path), sess_options=opts, providers=providers)

    def load_audio(self, audio_path: str | Path) -> np.ndarray:
        audio, _ = librosa.load(str(audio_path), sr=16000, mono=True)
        return audio.astype(np.float32)

    def extract_features(self, audio: np.ndarray) -> torch.Tensor:
        features = self.feature_extractor(
            audio,
            sampling_rate=16000,
            return_tensors="pt",
        ).input_features
        return features.to(self.device)

    @torch.no_grad()
    def encode(self, input_features: torch.Tensor) -> np.ndarray:
        if self.device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=self.torch_dtype):
                output = self.encoder.audio_tower(input_features).last_hidden_state
        else:
            output = self.encoder.audio_tower(input_features).last_hidden_state
        return output.float().cpu().numpy()

    def run_ctc(self, encoder_output: np.ndarray) -> np.ndarray:
        outputs = self.ctc_session.run(None, {self.ctc_input_name: encoder_output.astype(np.float32)})
        return outputs[0]

    def greedy_decode(self, logits: np.ndarray) -> tuple[str, List[int]]:
        ids = logits[0].argmax(axis=-1).astype(np.int64).tolist()
        collapsed: List[int] = []
        previous = None
        for token_id in ids:
            if token_id != previous:
                collapsed.append(token_id)
            previous = token_id

        kept_ids = [token_id for token_id in collapsed if token_id != self.blank_id]
        text = "".join(self.id2token.get(token_id, "") for token_id in kept_ids)
        return text, kept_ids

    def transcribe(
        self,
        audio_path: str | Path,
        hotwords_path: str | Path | None = None,
        hotwords: Optional[List[str]] = None,
        max_hotwords: int = 10,
    ) -> TranscriptionResult:
        if hotwords is not None or hotwords_path is not None:
            self.hotword_matcher = HotwordMatcher(hotwords if hotwords is not None else load_hotwords(hotwords_path))

        timings: Dict[str, float] = {}

        t0 = time.perf_counter()
        audio = self.load_audio(audio_path)
        timings["load_audio"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        input_features = self.extract_features(audio)
        timings["features"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        encoder_output = self.encode(input_features)
        timings["encoder"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        logits = self.run_ctc(encoder_output)
        timings["ctc_onnx"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        text, token_ids = self.greedy_decode(logits)
        timings["greedy_decode"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        matches = self.hotword_matcher.match(text, max_results=max_hotwords)
        timings["hotword"] = time.perf_counter() - t0

        return TranscriptionResult(text=text, hotwords=matches, token_ids=token_ids, timings=timings)

    def cleanup(self) -> None:
        self.ctc_session = None
        self.encoder = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
