import ctypes
import re
import time
from typing import Any, Optional

import numpy as np

from . import llama_cpp_bindings as llama
from .display import DisplayReporter
from .schema import LLMDecodeResult


class LLMDecoder:
    """LLM embedding-injection generation loop with repetition melt-down protection."""

    def __init__(self, models):
        self.models = models
        self.stop_tokens = [59246, 59253, 59255]

    def decode(
        self,
        full_embd: Any,
        n_input_tokens: int,
        n_predict: int,
        stream_output: bool = False,
        reporter: Optional[DisplayReporter] = None,
        temperature: float = 0.3,
        top_p: float = 1.0,
        top_k: int = 50,
    ) -> LLMDecodeResult:
        res = LLMDecodeResult()
        t_inject_start = time.perf_counter()

        self.models.ctx.clear_kv_cache()
        batch_embd = llama.LlamaBatch(n_input_tokens, full_embd.shape[1], 1)
        batch_embd.set_embd(full_embd.astype(np.float32, copy=False))
        batch_embd.struct.token = ctypes.POINTER(llama.llama_token)()

        if self.models.ctx.decode(batch_embd) != 0:
            raise RuntimeError("Decode failed")

        res.t_inject = time.perf_counter() - t_inject_start

        t_gen_start = time.perf_counter()
        asr_decoder = llama.ASRStreamDecoder(self.models.vocab, reporter if stream_output else None)
        seed = int(np.random.randint(0, 2**31 - 1))

        ctx_ptr = self.models.ctx.ptr
        n_vocab = llama.llama_vocab_n_tokens(self.models.vocab)
        # temperature=0 时绕开 llama_sampler_sample：它每次调用都要把 n_vocab 个 logits 装成
        # llama_token_data 候选数组（59k 词表 ~0.18ms、152k ~0.21ms），greedy 只是在上面线性扫一遍；
        # 对同一块内存直接 numpy argmax 只要 ~17µs，每 token 省约 10%。llama_get_logits_ith 内部会
        # synchronize；指针指向 llama.cpp 自己的缓冲区，下一次 decode 会覆盖，必须当场取完。
        def pick_greedy():
            logits = np.ctypeslib.as_array(llama.llama_get_logits_ith(ctx_ptr, -1), shape=(n_vocab,))
            return int(logits.argmax())

        with llama.LlamaSampler(temperature=temperature, top_k=top_k, top_p=top_p, seed=seed) as smpl:
            pick = pick_greedy if temperature <= 0 else (lambda: smpl.sample(self.models.ctx, -1))
            for _ in range(n_predict):
                token_id = pick()

                if self.models.ctx.decode_token(token_id) != 0:
                    break

                if token_id == self.models.eos_token or token_id in self.stop_tokens:
                    break

                asr_decoder.push(token_id)

                if len(asr_decoder.tokens) >= 30 and len(set(asr_decoder.tokens[-30:])) <= 3:
                    res.is_aborted = True
                    break

        asr_decoder.flush()
        res.text = asr_decoder.generated_text
        res.n_gen = asr_decoder.tokens_generated
        res.t_gen = time.perf_counter() - t_gen_start
        return res
