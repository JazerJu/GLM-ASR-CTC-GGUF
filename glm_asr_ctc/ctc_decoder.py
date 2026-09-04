"""GLM-ASR warmup CTC ONNX decoder with Radar + phoneme hotword detection."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime

from .hotword.hot_phoneme import PhonemeCorrector
from .integrator import ResultIntegrator
from .radar import HotwordRadar
from .schema import CTCResult

logger = logging.getLogger("glm_asr_ctc")


FRAME_SHIFT_SECONDS = 0.02
DEFAULT_CTC_TOPK = 1  # 1 走 argmax 快路径；>1 才做完整 log_softmax + top-k


def load_ctc_tokens(filename: str | Path) -> Dict[int, str]:
    id2token: Dict[int, str] = {}
    if not os.path.exists(filename):
        return id2token
    with open(filename, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            token_part, idx_part = line.rsplit("	", 1)
            id2token[int(idx_part)] = json.loads(token_part)
    return id2token


class CharCTCTokenizer:
    """Thin char-level tokenizer adapter expected by HotwordRadar."""

    def __init__(self, tokens_path: str | Path):
        self.id2token = load_ctc_tokens(tokens_path)
        self.token2id = {token: token_id for token_id, token in self.id2token.items()}
        self._piece_size = (max(self.id2token) + 1) if self.id2token else 0

    def get_piece_size(self) -> int:
        return self._piece_size

    def get_piece(self, token_id: int) -> str:
        return self.id2token.get(int(token_id), "")

    def id_to_piece(self, token_id: int) -> str:
        return self.get_piece(token_id)

    def tokenize(self, text: str) -> List[int]:
        return [self.token2id[ch] for ch in text if ch in self.token2id]

    def encode(self, text: str) -> List[int]:
        return self.tokenize(text)

    def encode_as_pieces(self, text: str) -> List[str]:
        return [self.get_piece(token_id) for token_id in self.tokenize(text)]


class CTCDecoder:
    """Runs the exported GLM warmup CTC head and returns timestamped chars."""

    def __init__(
        self,
        model_path: str,
        tokens_path: str,
        onnx_provider: str = "CPU",
        dml_pad_to: int = 30,
        hotwords: Optional[List[str]] = None,
        similar_threshold: float = 0.72,
        replace_threshold: float = 0.85,
        blank_id: Optional[int] = None,
        argmax_in_graph: bool = True,
    ):
        self.argmax_in_graph = argmax_in_graph
        self.model_path = str(model_path)
        self.tokens_path = str(tokens_path)
        self.onnx_provider = onnx_provider.upper()
        self.dml_pad_to = dml_pad_to
        self.replace_threshold = replace_threshold
        self.id2token = load_ctc_tokens(tokens_path)
        # When the vocab contains the literal word "blank" (true for the GLM
        # tokenizer used by Phase-2), string matching picks the wrong id, so
        # callers can pass blank_id explicitly.
        self.blank_id = blank_id if blank_id is not None else self._detect_blank_id()
        self.tokenizer = CharCTCTokenizer(tokens_path)
        self.corrector = PhonemeCorrector(threshold=replace_threshold, similar_threshold=similar_threshold)
        self.radar = HotwordRadar([], self.tokenizer, frame_shift=FRAME_SHIFT_SECONDS)
        self.integrator = ResultIntegrator()
        self.update_hotwords(hotwords or [])
        self.sess = self._initialize_session()
        self.input_name = self.sess.get_inputs()[0].name
        self.input_dtype = np.float16 if "float16" in self.sess.get_inputs()[0].type else np.float32

    def _detect_blank_id(self) -> int:
        for token_id, token_text in self.id2token.items():
            clean = token_text.lower().strip()
            if clean in {"blank", "<blank>", "<blk>", "<pad>"}:
                return token_id
        return 0

    def _initialize_session(self):
        opts = onnxruntime.SessionOptions()
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        available = onnxruntime.get_available_providers()
        providers = ["CPUExecutionProvider"]
        if self.onnx_provider == "CUDA" and "CUDAExecutionProvider" in available:
            providers.insert(0, "CUDAExecutionProvider")
        elif self.onnx_provider in ("TENSORRT", "TRT") and "TensorrtExecutionProvider" in available:
            providers.insert(0, "TensorrtExecutionProvider")
        logger.info(f"[CTC] 加载模型: {os.path.basename(self.model_path)} (Providers: {providers}, argmax_in_graph={self.argmax_in_graph})")
        if not self.argmax_in_graph:
            return onnxruntime.InferenceSession(self.model_path, sess_options=opts, providers=providers)
        # 在图末尾追加 ArgMax，只回传 int64 帧级 id。logits [1,1504,59264] float32 在 30 秒音频上是 356MB，
        # 每次从显存拷回主机再 argmax 要 ~58ms；进图后 ~12ms，逐帧一致。viterbi 对齐要完整 logits，那条路
        # 由 engine 传 argmax_in_graph=False。
        import onnx
        from onnx import TensorProto, helper
        m = onnx.load(self.model_path)            # 外置 .onnx.data 一并读入，序列化后不依赖路径
        out = m.graph.output[0]
        if out.type.tensor_type.elem_type == TensorProto.INT64:
            return onnxruntime.InferenceSession(self.model_path, sess_options=opts, providers=providers)
        m.graph.node.append(helper.make_node("ArgMax", [out.name], ["indices"], axis=-1, keepdims=0))
        del m.graph.output[:]
        m.graph.output.append(helper.make_tensor_value_info("indices", TensorProto.INT64, ["batch", "time"]))
        return onnxruntime.InferenceSession(m.SerializeToString(), sess_options=opts, providers=providers)

    def update_hotwords(self, hotwords: List[str]):
        clean_hotwords = [item.strip() for item in (hotwords or []) if item and item.strip()]
        self.corrector.update_hotwords(clean_hotwords)
        self.radar.update_hotwords(clean_hotwords)
        logger.info(f"[CTC] 热词已更新 (热词数: {len(clean_hotwords)})")

    def decode(
        self,
        enc_output: Any,
        enable_ctc: bool,
        max_hotwords: int = 10,
        top_k: int = DEFAULT_CTC_TOPK,
        keep_logits: bool = False,
    ) -> Tuple[List[CTCResult], List[str], Dict[str, float]]:
        t_stats = {"infer": 0.0, "decode": 0.0, "radar": 0.0, "integrate": 0.0, "hotword": 0.0}
        if not enable_ctc or self.sess is None:
            return [], [], t_stats

        t0 = time.perf_counter()
        topk_log_probs, topk_indices = self._infer_topk(enc_output, top_k=top_k, keep_logits=keep_logits)
        t_stats["infer"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        top1_indices = topk_indices[:, 0]
        top1_probs = np.exp(topk_log_probs[:, 0])
        ctc_text, ctc_results = self._greedy_decode(top1_indices, top1_probs)
        t_stats["decode"] = time.perf_counter() - t0

        # Pipeline A (radar + integrator) removed: CapsWriter-Offline's design
        # uses only PhonemeCorrector (Pipeline B) running on the collapsed
        # CTC text. The radar scanned raw top-k frames and produced false
        # positives (e.g. English "Claude" matched via top-2..top-20 noise on
        # Chinese speech) that polluted the LLM prompt. PhonemeCorrector's
        # DP fuzzy substring match on actual decoded text is the correct
        # mechanism for hotword extraction.

        # The CTC text itself is NEVER modified — it serves two purposes:
        #   1. Input for hotword matching (corrector.correct returns candidates)
        #   2. Timestamp source for CTCAligner against the LLM output
        # The LLM decoder regenerates text from audio embeddings + prompt;
        # it does not consume CTC text. So any "corrected_text" from the
        # corrector is discarded — only the hotword candidate list is kept.

        t0 = time.perf_counter()
        hotwords: List[str] = []
        if self.corrector.hotwords and ctc_text:
            _, hotwords = self._correct(ctc_text, max_hotwords)
        t_stats["hotword"] = time.perf_counter() - t0

        return ctc_results, hotwords, t_stats

    def _infer_topk(self, enc_output: Any, top_k: int, keep_logits: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        logits_out = self.sess.run(None, {self.input_name: enc_output.astype(self.input_dtype, copy=False)})[0]
        if not isinstance(logits_out, np.ndarray):
            raise RuntimeError("CTC ONNX output is not a numpy array")
        if logits_out.dtype == np.int64:          # ArgMax 已在图里做完，回传的就是帧级 id
            idx = (logits_out[0] if logits_out.ndim == 2 else logits_out).astype(np.int64, copy=False)
            self.last_logits = None
            return np.zeros((idx.shape[0], 1), dtype=np.float32), idx[:, None]

        logits = logits_out[0] if logits_out.ndim == 3 else logits_out
        if logits.ndim != 2:
            raise RuntimeError(f"Unexpected CTC logits shape: {logits_out.shape}")
        self.last_logits = logits.astype(np.float32, copy=False) if keep_logits else None

        k = min(max(1, int(top_k or DEFAULT_CTC_TOPK)), logits.shape[-1])
        if k == 1:
            # 贪心解码只消费 top-1 的下标。top-k 其余各列和 CTCResult.score 在
            # radar 删除后已无任何读者，而完整 log_softmax + top-k 在 30s 音频的
            # 1504x59264 logits 上要 ~550ms（5070 Ti），argmax 只要 ~16ms，
            # 输出逐字一致。log-prob 一律填 0（score=1.0）只为保持接口形状。
            idx = logits.argmax(axis=-1).astype(np.int64, copy=False)
            return np.zeros((idx.shape[0], 1), dtype=np.float32), idx[:, None]
        # 纯 numpy 的 log_softmax + top-k。这里原本只为两行调用就 import 了
        # PyTorch，使整个 ONNX 运行时被迫依赖它 —— 而导出 ONNX 的意义正是
        # 运行时不需要 PyTorch。数值等价（都先减逐行最大值做稳定化），
        # 返回按降序排列，与 topk 的语义一致。
        x = logits.astype(np.float32, copy=False)
        x = x - x.max(axis=-1, keepdims=True)
        log_probs = x - np.log(np.exp(x).sum(axis=-1, keepdims=True))
        idx = np.argpartition(-log_probs, k - 1, axis=-1)[..., :k]
        vals = np.take_along_axis(log_probs, idx, axis=-1)
        order = np.argsort(-vals, axis=-1)
        return (np.take_along_axis(vals, order, axis=-1),
                np.take_along_axis(idx, order, axis=-1).astype(np.int64, copy=False))

    def _greedy_decode(self, top1_indices: np.ndarray, top1_probs: Optional[np.ndarray] = None) -> Tuple[str, List[CTCResult]]:
        ids = top1_indices.astype(np.int64, copy=False).tolist()
        collapsed: List[Tuple[int, int]] = []
        if ids:
            current = ids[0]
            start_idx = 0
            for idx, token_id in enumerate(ids[1:], start=1):
                if token_id != current:
                    collapsed.append((int(current), start_idx))
                    current = token_id
                    start_idx = idx
            collapsed.append((int(current), start_idx))

        results: List[CTCResult] = []
        for token_id, start_idx in collapsed:
            if token_id == self.blank_id:
                continue
            token = self.id2token.get(token_id, "")
            if not token:
                continue
            score = float(top1_probs[start_idx]) if top1_probs is not None and start_idx < len(top1_probs) else 1.0
            results.append(CTCResult(text=token, timestamp=max(start_idx * FRAME_SHIFT_SECONDS, 0.0), score=score))

        return "".join(result.text for result in results), results

    def _integrate(self, ctc_results: List[CTCResult], detected_hotwords: List[Dict[str, Any]]) -> Tuple[str, List[CTCResult]]:
        # Pipeline A (radar + integrator) is detection-only by design — its
        # role is to surface hotword candidates for the LLM prompt (via the
        # `hotwords` return value) and to provide frame-level evidence to
        # Pipeline B. Text replacement authority belongs to Pipeline B
        # (PhonemeCorrector with replace_threshold=0.85) because phoneme
        # similarity is a more reliable gate than top-k frame probability.
        # Setting replace_threshold=1.0 here disables Pipeline A replacement
        # (radar prob is arithmetic mean of top-k probs, never reaches 1.0).
        greedy_fmt = [{"text": item.text, "timestamp": item.timestamp} for item in ctc_results]
        integrated_list = self.integrator.integrate(
            greedy_fmt, detected_hotwords, replace_threshold=1.0
        )
        new_results = [
            CTCResult(text=item["text"], timestamp=item["timestamp"], score=1.0)
            for item in integrated_list
            if item.get("text")
        ]
        return "".join(item.text for item in new_results), new_results

    def _correct(self, text: str, max_hotwords: int) -> Tuple[str, List[str]]:
        result = self.corrector.correct(text, k=max_hotwords)
        candidates: List[str] = []
        for _, hotword, _ in result.matchs:
            candidates.append(hotword)
        for _, hotword, _ in result.similars:
            candidates.append(hotword)
        return result.text, self._dedupe(candidates)

    @staticmethod
    def _dedupe(items: List[str]) -> List[str]:
        seen = set()
        deduped: List[str] = []
        for item in items:
            key = item.strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            deduped.append(item.strip())
        return deduped
