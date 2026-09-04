"""Top-level GLM-ASR GGUF inference engine."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional

from . import llama_cpp_bindings as llama
from .ctc_decoder import CTCDecoder
from .encoder import GLMAudioEncoder
from .pipeline import InferencePipeline
from .prompt_builder import PromptBuilder
from .schema import TranscriptionResult
from .transcriber import AudioTranscriber
from .utils import timer, vprint


@dataclass
class ASREngineConfig:
    model_id: str = "/data/.cache/huggingface/hub/models--zai-org--GLM-ASR-Nano-2512/snapshots/61ba4e0b3309b6656edea3e93e419f7bd5c61957"
    encoder_onnx_path: str = "model/GLM-ASR-Encoder.q4.onnx"
    projector_onnx_path: str = "model/GLM-ASR-Projector.fp16.onnx"
    ctc_onnx_path: str = "model/GLM-ASR-CTC-Warmup.fp32.onnx"
    decoder_gguf_path: str = "model/GLM-ASR-Nano-Decoder.q5_k_m.gguf"
    tokens_path: str = "model/tokens.txt"
    enable_ctc: bool = True
    n_predict: int = 512
    n_threads: Optional[int] = None
    n_threads_batch: Optional[int] = None
    n_ubatch: int = 512
    similar_threshold: float = 0.72
    replace_threshold: float = 0.85
    max_hotwords: int = 10
    sample_rate: int = 16000
    onnx_provider: str = "CPU"
    ctc_topk: int = 1
    dml_pad_to: int = 30
    llm_use_gpu: bool = True
    n_ctx: int = 4096
    hotwords: List[str] = field(default_factory=list)
    verbose: bool = True
    device: Optional[str] = None
    ctc_blank_id: Optional[int] = None
    aligner: str = "nw"


class Models:
    """Owns all heavyweight GLM-ASR inference components."""

    def __init__(self, config: ASREngineConfig):
        self.config = config
        self.encoder = None
        self.ctc_decoder = None
        self.model = None
        self.ctx = None
        self.vocab = None
        self.eos_token = None
        self.embedding_table = None
        self.prompt_builder = None
        try:
            _, elapsed = timer(self._load_models, self.config.verbose)
            vprint(f"✓ 模型加载完成 (耗时: {elapsed:.2f}s)", self.config.verbose)
        except Exception as exc:
            vprint(f"✗ 初始化失败: {exc}", self.config.verbose)
            import traceback
            traceback.print_exc()
            raise RuntimeError(f"模型初始化失败: {exc}") from exc

    def _load_models(self, verbose: bool):
        vprint("[1/6] 加载 GGUF LLM 解码器 (GPU)...", verbose)
        self.model = llama.LlamaModel(self.config.decoder_gguf_path, use_gpu=self.config.llm_use_gpu)
        self.vocab = self.model.vocab
        self.eos_token = self.model.eos_token

        vprint("[2/6] 加载 GGUF token embedding 表...", verbose)
        self.embedding_table = llama.get_token_embeddings_gguf(self.config.decoder_gguf_path)

        vprint("[3/6] 创建 llama.cpp 上下文...", verbose)
        self.ctx = llama.LlamaContext(
            self.model,
            n_ctx=self.config.n_ctx,
            n_batch=self.config.n_ctx,
            n_ubatch=self.config.n_ubatch,
            n_threads=self.config.n_threads,
        )

        vprint("[4/6] 加载 GLM-ASR Encoder ONNX...", verbose)
        self.encoder = GLMAudioEncoder(
            encoder_onnx_path=self.config.encoder_onnx_path,
            model_id=self.config.model_id,
            onnx_provider=self.config.onnx_provider,
            device=self.config.device,
            projector_onnx_path=self.config.projector_onnx_path,
        )

        vprint("[5/6] 加载 CTC ONNX 解码器...", verbose)
        self.ctc_decoder = CTCDecoder(
            model_path=self.config.ctc_onnx_path,
            tokens_path=self.config.tokens_path,
            onnx_provider=self.config.onnx_provider,
            dml_pad_to=self.config.dml_pad_to,
            hotwords=self.config.hotwords,
            similar_threshold=self.config.similar_threshold,
            replace_threshold=self.config.replace_threshold,
            blank_id=self.config.ctc_blank_id,
            argmax_in_graph=(getattr(self.config, "aligner", "nw") != "viterbi"),
        )

        vprint("[6/6] 初始化 GLM prompt builder...", verbose)
        self.prompt_builder = PromptBuilder(self.vocab, self.embedding_table)

    @property
    def glm_model(self):
        return None

    def cleanup(self):
        self.ctx = None
        self.model = None
        self.encoder = None
        self.ctc_decoder = None
        print("[GLM-ASR] 资源已释放")


class GLMASREngine:
    """Facade matching the Fun-ASR-GGUF engine shape."""

    def __init__(self, config: ASREngineConfig):
        self.config = config
        self.models = Models(config)
        self.pipeline = InferencePipeline(self.models)
        self.create_stream = self.pipeline.create_stream
        self.decode_stream = self.pipeline.decode_stream
        self.transcriber = AudioTranscriber(self.pipeline, self.config.sample_rate)
        self.transcribe = self.transcriber.transcribe

    def update_hotwords(self, hotwords: List[str]):
        if self.models.ctc_decoder is None:
            raise RuntimeError("CTC decoder is not initialized")
        self.models.ctc_decoder.update_hotwords(hotwords)

    def cleanup(self):
        self.models.cleanup()
