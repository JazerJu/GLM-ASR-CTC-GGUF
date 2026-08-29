import numpy as np
from typing import Optional

from .ctc_aligner import CTCAligner
from .display import DisplayReporter
from .llm_decoder import LLMDecoder
from .schema import DecodeResult, RecognitionStream, Timings
from .utils import timer


_SILENT_REPORTER = DisplayReporter(verbose=False)


class InferencePipeline:
    """GLM-ASR conductor: encoder/projector, CTC, prompt, LLM, alignment."""

    def __init__(self, models):
        self.models = models
        self.llm_decoder = LLMDecoder(models)
        self.forced_aligner = None

    def create_stream(self) -> RecognitionStream:
        return RecognitionStream(sample_rate=self.models.config.sample_rate)

    def decode_stream(
        self,
        stream: RecognitionStream,
        language: Optional[str] = None,
        context: Optional[str] = None,
        verbose: bool = True,
        reporter: Optional[DisplayReporter] = None,
        temperature: float = 0.3,
        top_p: float = 1.0,
        top_k: int = 50,
        timestamp_offset: float = 0.0,
    ) -> DecodeResult:
        reporter = reporter or _SILENT_REPORTER
        timings = Timings()

        if stream.audio_data is None or len(stream.audio_data) < 1600:
            return DecodeResult(text="", timings=timings)

        reporter.print("\n[2] 音频编码 + projector...")
        (audio_embd, enc_output), timings.encode = timer(self.models.encoder.encode, stream.audio_data)
        reporter.print(f"    Encoder: {enc_output.shape} -> Audio embd: {audio_embd.shape}")
        reporter.print(f"    耗时: {timings.encode * 1000:.2f}ms")

        reporter.print("\n[3] CTC 解码...")
        use_viterbi = getattr(self.models.config, "aligner", "nw") == "viterbi"
        (ctc_results, hotwords, ctc_times), timings.ctc = timer(
            self.models.ctc_decoder.decode,
            enc_output,
            self.models.config.enable_ctc,
            self.models.config.max_hotwords,
            top_k=self.models.config.ctc_topk,
            keep_logits=use_viterbi,
        )
        ctc_text = "".join(r.text for r in ctc_results)
        reporter.print(f"    CTC first-pass: {ctc_text}", force=True)
        reporter.print(f"    热词: {hotwords}", force=True)
        t_detail = " | ".join(f"{k}:{v * 1000:.1f}ms" for k, v in ctc_times.items() if v > 0)
        reporter.print(f"    耗时: {timings.ctc * 1000:.2f}ms ({t_detail})")

        reporter.print("\n[4] 准备 GLM Prompt...")
        (p_embd, s_embd, n_p, n_s, p_text), timings.prepare = timer(
            self.models.prompt_builder.build_prompt,
            hotwords,
            language,
            context,
        )
        if reporter.verbose and reporter.skip_technical is False:
            reporter.print("-" * 15 + " GLM Prompt " + "-" * 15 + "\n" + p_text + "\n" + "-" * 42)
        reporter.print(f"    Prefix: {n_p} tokens")
        reporter.print(f"    Suffix: {n_s} tokens")

        reporter.print("\n[5] LLM 解码...")
        reporter.print("=" * 70)
        full_embd = np.concatenate([p_embd, audio_embd.astype(np.float32, copy=False), s_embd], axis=0)
        n_input_tokens = full_embd.shape[0]

        llm_res = None
        current_temp = temperature
        for retry_idx in range(4):
            llm_res = self.llm_decoder.decode(
                full_embd,
                n_input_tokens,
                self.models.config.n_predict,
                stream_output=verbose,
                reporter=reporter,
                temperature=current_temp,
                top_p=top_p,
                top_k=top_k,
            )
            if not llm_res.is_aborted:
                break
            llm_res.text += "====解码有误，强制熔断===="
            current_temp += 0.3
            reporter.print(f"\n\n[!] 解码有误，熔断重试 (温度设为 {current_temp:.1f}, retry: {retry_idx})\n", force=True)

        text = (llm_res.text if llm_res else "").strip()
        timings.inject = llm_res.t_inject if llm_res else 0.0
        timings.llm_generate = llm_res.t_gen if llm_res else 0.0
        reporter.print("\n" + "=" * 70)
        reporter.print(f"    LLM corrected: {text}", force=True)

        reporter.print("\n[6] 时间戳对齐")
        if use_viterbi:
            if self.forced_aligner is None:
                from .forced_aligner import CTCForcedAligner

                self.forced_aligner = CTCForcedAligner(
                    self.models.config.model_id,
                    blank_id=self.models.ctc_decoder.blank_id,
                    id2token=self.models.ctc_decoder.id2token,
                )
            logits = self.models.ctc_decoder.last_logits
            aligned, timings.align = timer(
                self.forced_aligner.align, logits, text, timestamp_offset=timestamp_offset
            )
        else:
            aligned, timings.align = timer(CTCAligner.align, ctc_results, text, timestamp_offset=timestamp_offset)
        tokens = [seg[0] for seg in aligned]
        timestamps = [seg[1] for seg in aligned]
        reporter.print(f"    对齐耗时: {timings.align * 1000:.2f}ms")
        preview = " ".join(f"{r[0]}({r[1]:.2f}s)" for r in aligned[:10])
        if len(aligned) > 10:
            preview += " ..."
        reporter.print(f"    结果预览: {preview}")

        stream.set_result(text=text, timestamps=timestamps, tokens=tokens)
        return DecodeResult(
            text=text,
            ctc_results=ctc_results,
            aligned=aligned,
            audio_embd=audio_embd,
            n_prefix=n_p,
            n_suffix=n_s,
            n_gen=llm_res.n_gen if llm_res else 0,
            timings=timings,
            hotwords=hotwords,
            is_aborted=llm_res.is_aborted if llm_res else False,
        )
