"""GLM-ASR prompt embedding builder."""

from typing import Any, List, Optional, Tuple

import numpy as np

import logging
logger = logging.getLogger("glm_asr_ctc")
from . import llama_cpp_bindings as llama


class PromptBuilder:
    """Build GLM-4 style text prompt embeddings around injected audio embeddings."""

    def __init__(self, vocab, embedding_table):
        self.vocab = vocab
        self.embedding_table = embedding_table

    def build_prompt(
        self,
        hotwords: Optional[List[str]] = None,
        language: Optional[str] = None,
        context: Optional[str] = None,
    ) -> Tuple[Any, Any, int, int, str]:
        text_prompt = ""
        if context:
            text_prompt = f"请结合上下文信息，更加准确地完成语音转写任务。\n\n\n**上下文信息：**{context}\n\n\n"
            logger.info(f"上下文信息：{context}")

        if hotwords:
            hotwords_str = ", ".join(hotwords)
            text_prompt += f"热词列表：[{hotwords_str}]\n"
            logger.info(f"热词列表：{hotwords_str}")

        text_prompt += "Please transcribe this audio into text"

        prefix_text = "<|user|>\n<|begin_of_audio|>"
        suffix_text = f"<|end_of_audio|>\n{text_prompt}<|assistant|>\n"
        prompt_text = prefix_text + "<|pad|>" + suffix_text

        prefix_tokens = llama.text_to_tokens(self.vocab, prefix_text, add_special=False, parse_special=True)
        suffix_tokens = llama.text_to_tokens(self.vocab, suffix_text, add_special=False, parse_special=True)

        prefix_embd = self.embedding_table[prefix_tokens].astype(np.float32)
        suffix_embd = self.embedding_table[suffix_tokens].astype(np.float32)

        return prefix_embd, suffix_embd, len(prefix_tokens), len(suffix_tokens), prompt_text
