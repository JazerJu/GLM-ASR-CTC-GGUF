from __future__ import annotations

import os
import logging
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
import onnxruntime as ort

logger = logging.getLogger("glm_asr_ctc")

try:
    from transformers import AutoProcessor
except Exception:
    AutoProcessor = None


class GLMAudioEncoder:
    def __init__(
        self,
        encoder_onnx_path: str | Path,
        model_id: str = "",
        onnx_provider: str = "CPU",
        device: Optional[str] = None,
        projector_onnx_path: str | Path | None = None,
    ):
        self.encoder_onnx_path = Path(encoder_onnx_path)
        if not self.encoder_onnx_path.exists():
            raise FileNotFoundError(f"Encoder ONNX not found: {self.encoder_onnx_path}")

        self.feature_extractor = None
        if model_id and AutoProcessor is not None:
            try:
                self.feature_extractor = AutoProcessor.from_pretrained(
                    model_id, trust_remote_code=True,
                ).feature_extractor
            except Exception as exc:
                logger.warning("[Encoder] AutoProcessor failed: %s", exc)

        providers = ["CPUExecutionProvider"]
        if onnx_provider.upper() == "CUDA" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")

        n_threads = min(os.cpu_count() or 4, 6)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if 'CUDAExecutionProvider' not in providers:
            opts.intra_op_num_threads = n_threads
            opts.inter_op_num_threads = 2

        self.enc_session = ort.InferenceSession(
            str(self.encoder_onnx_path), sess_options=opts, providers=providers
        )
        self.enc_input_name = self.enc_session.get_inputs()[0].name
        enc_meta = self.enc_session.get_inputs()[0]
        self.enc_input_dtype = np.float16 if "float16" in str(enc_meta.type) else np.float32

        self.projector_onnx_path = (
            Path(projector_onnx_path) if projector_onnx_path else None
        )
        if self.projector_onnx_path and self.projector_onnx_path.exists():
            self.proj_session = ort.InferenceSession(
                str(self.projector_onnx_path), sess_options=opts, providers=providers
            )
            self.proj_input_name = self.proj_session.get_inputs()[0].name
            proj_meta = self.proj_session.get_inputs()[0]
            self.proj_input_dtype = np.float16 if "float16" in str(proj_meta.type) else np.float32
        else:
            self.proj_session = None

    def _extract_features(self, audio: np.ndarray) -> np.ndarray:
        audio_np = np.asarray(audio, dtype=np.float32)
        if self.feature_extractor is not None:
            extracted = self.feature_extractor(
                audio_np, sampling_rate=16000, return_tensors="np",
            ).input_features
            full = np.asarray(extracted, dtype=np.float32)
            hop = self.feature_extractor.hop_length
            n_expected = int(len(audio_np) / hop) + 1
            n_trim = min(n_expected, full.shape[2])
            pad_to = ((n_trim + 7) // 8) * 8
            if pad_to > full.shape[2]:
                trimmed = np.pad(full[:, :, :n_trim], ((0, 0), (0, 0), (0, pad_to - n_trim)))
            else:
                trimmed = full[:, :, :pad_to]
            return trimmed.astype(self.enc_input_dtype)
        else:
            import librosa
            window = np.hanning(401)[:-1]
            stft = np.abs(librosa.stft(audio_np, n_fft=400, hop_length=160,
                                       window=window, center=True, pad_mode="reflect")) ** 2
            mel_basis = librosa.filters.mel(sr=16000, n_fft=400, n_mels=128)
            mel = mel_basis @ stft
            mel = np.log10(np.maximum(mel, 1e-10))
            mel = np.maximum(mel - 1.0, -1.0) / 4.0
            n_frames = mel.shape[1]
            pad_to = ((n_frames + 7) // 8) * 8
            if pad_to > n_frames:
                mel = np.pad(mel, ((0, 0), (0, pad_to - n_frames)))
            return mel[np.newaxis, ...].astype(self.enc_input_dtype)

    def encode(self, audio: Any) -> Tuple[np.ndarray, np.ndarray]:
        features = self._extract_features(audio)

        enc_out = self.enc_session.run(None, {self.enc_input_name: features})
        enc_output = enc_out[0]
        if enc_output.ndim == 2:
            enc_output_3d = enc_output[np.newaxis, ...]
        else:
            enc_output_3d = enc_output

        if self.proj_session is not None:
            proj_in = enc_output_3d.astype(self.proj_input_dtype)
            proj_out = self.proj_session.run(None, {self.proj_input_name: proj_in})
            audio_embd = proj_out[0]
            if audio_embd.ndim == 3:
                audio_embd = audio_embd[0]
            return audio_embd.astype(np.float32), enc_output_3d

        if len(enc_out) > 1:
            audio_embd = enc_out[1]
            if audio_embd.ndim == 3:
                audio_embd = audio_embd[0]
            return audio_embd.astype(np.float32), enc_output_3d

        raise RuntimeError("No audio_embd output")
