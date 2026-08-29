"""Probability-space CTC forced alignment (Viterbi).

Companion to ctc_aligner.CTCAligner (the NW char-level default). This module
aligns the LLM-corrected text directly onto the CTC log-probability field, so
tokens the greedy pass dropped (low-probability English terms) still receive
measured timestamps instead of pure interpolation.

The CTC vocab is the GLM-ASR-Nano native tokenizer (verified id-identical),
so the reference is encoded with AutoTokenizer and ids need no mapping.
"""

from __future__ import annotations

import re
import string
from typing import List, Optional, Tuple

import numpy as np

from .ctc_aligner import CTCAligner

FRAME_SHIFT_SECONDS = 0.02
_PUNCT = set(string.punctuation + "，。！？；：、""''（）《》【】—…·「」『』￥·") - {"'"}
_STRIP_RE = re.compile(r"[\s\u3000]+")

_NEG = -1e30


class CTCForcedAligner:
    def __init__(self, tokenizer_dir: str, blank_id: int, id2token=None):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, use_fast=True)
        self.blank_id = blank_id
        self.id2token = id2token or {}
        self._vocab = self.tokenizer.get_vocab()

    def _encode_reference(self, text: str):
        """Encode text minus punctuation the CTC never emits.

        Returns (ref_ids, kept_positions) where kept_positions[i] is the char
        index in `text` covered by the cleaned string position i.
        """
        cleaned, kept_positions = [], []
        for idx, ch in enumerate(text):
            if ch in _PUNCT:
                continue
            cleaned.append(ch)
            kept_positions.append(idx)
        clean_text = _STRIP_RE.sub(" ", "".join(cleaned)).strip()
        if not clean_text:
            return [], [], []
        enc = self.tokenizer(clean_text, add_special_tokens=False, return_offsets_mapping=True)
        ref_ids = enc["input_ids"]
        offsets = enc["offset_mapping"]
        # map cleaned-string char span -> original char span
        orig_spans = []
        for cs, ce in offsets:
            if cs == ce:
                orig_spans.append((None, None))
                continue
            orig_spans.append((kept_positions[cs], kept_positions[ce - 1]))
        return ref_ids, orig_spans, [ch for ch in clean_text]

    def _gather_logprobs(self, logits: np.ndarray, ref_ids: List[int]) -> np.ndarray:
        """Chunked log_softmax over the full vocab, gathered to (L+1, T).

        Row 0 is blank; row i+1 is ref_ids[i].
        """
        cols = np.asarray([self.blank_id] + list(ref_ids), dtype=np.int64)
        T = logits.shape[0]
        out = np.empty((cols.shape[0], T), dtype=np.float32)
        chunk = 256
        for s in range(0, T, chunk):
            block = logits[s : s + chunk].astype(np.float32, copy=False)
            block -= block.max(axis=1, keepdims=True)
            ex = np.exp(block)
            lse = np.log(ex.sum(axis=1, keepdims=True))
            logp = block - lse
            out[:, s : s + chunk] = logp[:, cols].T
        return out

    def _viterbi(self, logp: np.ndarray, ref_ids: List[int]) -> List[Tuple[int, int]]:
        """Standard CTC Viterbi. Returns [(start_frame, end_frame)] per ref token."""
        L = len(ref_ids)
        S = 2 * L + 1
        T = logp.shape[1]
        emit_idx = np.zeros(S, dtype=np.int64)
        for s in range(S):
            emit_idx[s] = 0 if s % 2 == 0 else 1 + (s - 1) // 2

        # predecessor table: pred[s] = list of allowed previous states
        preds = []
        for s in range(S):
            p = [s]
            if s >= 1:
                p.append(s - 1)
            if s >= 3 and s % 2 == 1:
                i = (s - 1) // 2
                if ref_ids[i] != ref_ids[i - 1]:
                    p.append(s - 2)
            preds.append(p)

        dp = np.full(S, _NEG, dtype=np.float32)
        dp[0] = logp[emit_idx[0], 0]
        if S > 1:
            dp[1] = logp[emit_idx[1], 0]
        bp = np.zeros((T, S), dtype=np.int16)

        P = np.full((S, 3), _NEG, dtype=np.float32)
        for t in range(1, T):
            for k in (0, 1, 2):
                P[:, k] = _NEG
            for s in range(S):
                ps = preds[s]
                for k, p in enumerate(ps):
                    P[s, k] = dp[p]
            choice = np.argmax(P, axis=1)
            new_dp = logp[emit_idx, t] + P[np.arange(S), choice]
            for s in range(S):
                bp[t, s] = preds[s][choice[s]]
            dp = new_dp

        # backtrack from the best final state (last blank or last token)
        if S > 1 and dp[S - 2] > dp[S - 1]:
            s = S - 2
        else:
            s = S - 1
        state_path = np.zeros(T, dtype=np.int64)
        for t in range(T - 1, -1, -1):
            state_path[t] = s
            if t > 0:
                s = bp[t, s]

        spans = [(0, 0)] * L
        for i in range(L):
            s = 2 * i + 1
            frames = np.nonzero(state_path == s)[0]
            if frames.size:
                spans[i] = (int(frames[0]), int(frames[-1]))
            else:
                prev_end = spans[i - 1][1] if i > 0 else 0
                spans[i] = (prev_end, prev_end)
        return spans

    def align(
        self,
        logits: np.ndarray,
        llm_text: str,
        timestamp_offset: float = 0.0,
    ) -> List[List]:
        """Same output contract as CTCAligner.align: [[token, start_ts], ...]."""
        if not llm_text:
            return []
        ref_ids, orig_spans, _ = self._encode_reference(llm_text)
        if not ref_ids:
            return []

        logits = logits[0] if logits.ndim == 3 else logits
        logp = self._gather_logprobs(logits, ref_ids)
        spans = self._viterbi(logp, ref_ids)

        n = len(llm_text)
        char_ts = np.full(n, np.nan)
        for i, ((a, b), (f0, f1)) in enumerate(zip(orig_spans, spans)):
            if a is None:
                continue
            t0 = max(f0 * FRAME_SHIFT_SECONDS, 0.0)
            t1 = max((f1 + 1) * FRAME_SHIFT_SECONDS, t0)
            if b > a:
                for c in range(a, b + 1):
                    char_ts[c] = t0 + (t1 - t0) * (c - a) / (b - a)
            else:
                char_ts[a] = t0

        # fill punctuation / unaligned chars by linear interpolation
        known = np.nonzero(~np.isnan(char_ts))[0]
        if known.size == 0:
            return []
        for c in range(n):
            if not np.isnan(char_ts[c]):
                continue
            prev_k = known[known < c]
            next_k = known[known > c]
            if prev_k.size and next_k.size:
                p, q = prev_k[-1], next_k[0]
                char_ts[c] = char_ts[p] + (char_ts[q] - char_ts[p]) * (c - p) / (q - p)
            elif prev_k.size:
                char_ts[c] = char_ts[prev_k[-1]] + 0.05
            else:
                char_ts[c] = max(char_ts[next_k[0]] - 0.05, 0.0)

        final_chars = [[llm_text[c], max(float(char_ts[c]) + timestamp_offset, 0.0)] for c in range(n)]
        return CTCAligner._merge_english_words(final_chars)
