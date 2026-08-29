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

        # 特征提取器三级回退。**必须拿到一个** —— 下面 _extract_features 的
        # 手写 librosa 分支是最后兜底，它与训练时的归一化不完全一致，
        # 静默走到那里会让 CTC 全部输出 blank、转写变成空串（本仓库真出过）。
        self.feature_extractor = None
        errors = []
        if model_id and AutoProcessor is not None:
            try:
                self.feature_extractor = AutoProcessor.from_pretrained(
                    model_id, trust_remote_code=True,
                ).feature_extractor
            except Exception as exc:
                errors.append(f"AutoProcessor: {exc}")
        if self.feature_extractor is None and model_id:
            # 官方快照里只有 processor_config.json，没有 preprocessor_config.json，
            # AutoProcessor 会失败；直接建 WhisperFeatureExtractor 即可。
            try:
                from transformers import WhisperFeatureExtractor
                self.feature_extractor = WhisperFeatureExtractor.from_pretrained(model_id)
            except Exception as exc:
                errors.append(f"WhisperFeatureExtractor.from_pretrained: {exc}")
        if self.feature_extractor is None:
            try:
                from transformers import WhisperFeatureExtractor
                # GLM-ASR 的前端就是 Whisper 的：128 mel、hop 160、n_fft 400
                self.feature_extractor = WhisperFeatureExtractor(
                    feature_size=128, sampling_rate=16000, hop_length=160,
                    n_fft=400, chunk_length=30,
                )
            except Exception as exc:
                errors.append(f"WhisperFeatureExtractor(): {exc}")
        if self.feature_extractor is None:
            import sys as _sys
            print("[Encoder] 警告：拿不到 WhisperFeatureExtractor，回退到手写 mel，"
                  "识别结果可能为空。原因：" + "; ".join(errors), file=_sys.stderr)
            logger.warning("[Encoder] feature extractor unavailable: %s", errors)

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

        self.proj_input_dim = None
        self.projector_onnx_path = (
            Path(projector_onnx_path) if projector_onnx_path else None
        )
        if self.projector_onnx_path and self.projector_onnx_path.exists():
            self.proj_session = ort.InferenceSession(
                str(self.projector_onnx_path), sess_options=opts, providers=providers
            )
            self.proj_input_name = self.proj_session.get_inputs()[0].name
            shape = self.proj_session.get_inputs()[0].shape
            self.proj_input_dim = shape[-1] if isinstance(shape[-1], int) else None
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
            # Whisper 的归一化：先取 log10，再按**全局最大值**做 80 dB 动态范围
            # 钳位，最后 (x+4)/4 缩放。原来写的是 max(x-1, -1)/4，既没有钳位、
            # 偏移也不对，产出的特征分布是 [-0.25, 0.21]（官方是 [-0.54, 1.46]），
            # 离训练分布太远，CTC 会整段输出 blank。
            mel = np.log10(np.maximum(mel, 1e-10))
            mel = np.maximum(mel, mel.max() - 8.0)
            mel = (mel + 4.0) / 4.0
            n_frames = mel.shape[1]
            pad_to = ((n_frames + 7) // 8) * 8
            if pad_to > n_frames:
                mel = np.pad(mel, ((0, 0), (0, pad_to - n_frames)))
            return mel[np.newaxis, ...].astype(self.enc_input_dtype)

    def _stack_frames(self, enc_output_3d: np.ndarray) -> np.ndarray:
        """[B, T, D] -> [B, T//k, D*k]，k 由投影器的输入维度推出。

        GLM-ASR 的投影器吃的是**堆叠后**的特征（1280 x 4 = 5120），导出时的
        dummy 就是 [1, 375, 5120]（1500 帧 / 4）。原来这里把 1280 维原样喂进去，
        ONNX Runtime 直接报 "Got: 1280 Expected: 5120"。不足 k 的尾巴补零。
        """
        b, t, d = enc_output_3d.shape
        want = self.proj_input_dim
        if want is None or want == d:
            return enc_output_3d
        k, rem = divmod(want, d)
        if rem or k < 1:
            raise RuntimeError(
                f"投影器输入维 {want} 不是编码器输出维 {d} 的整数倍，无法堆叠")
        pad = (-t) % k
        if pad:
            enc_output_3d = np.pad(enc_output_3d, ((0, 0), (0, pad), (0, 0)))
        return enc_output_3d.reshape(b, (t + pad) // k, want)

    def encode(self, audio: Any) -> Tuple[np.ndarray, np.ndarray]:
        features = self._extract_features(audio)

        enc_out = self.enc_session.run(None, {self.enc_input_name: features})
        enc_output = enc_out[0]
        if enc_output.ndim == 2:
            enc_output_3d = enc_output[np.newaxis, ...]
        else:
            enc_output_3d = enc_output

        if self.proj_session is not None:
            proj_in = self._stack_frames(enc_output_3d).astype(self.proj_input_dtype)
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
