# AGENTS.md — GLM-ASR-CTC-GGUF

## What This Repo Does

Converts [GLM-ASR-Nano-2512](https://huggingface.co/zai-org/GLM-ASR-Nano-2512)
plus a trained CTC head into ONNX (fp32 / fp16 / int4) + GGUF for offline
inference. Hybrid runtime: ONNX Runtime for Encoder / Projector / CTC,
llama.cpp for the LLM decoder. Structure mirrors
[Fun-ASR-GGUF](https://github.com/HaujetZhao/Fun-ASR-GGUF).

## Export Pipeline (strict order)

All output goes to `./model/`. Paths live in `export_config.py`.

| Step | Script | What it does |
|------|--------|-------------|
| 1 | `01-Export-ONNX-FP32.py` | encoder + projector + CTC head → fp32 ONNX; `tokens-phase2.txt` |
| 2 | `02-Optimize-ONNX.py` | ORT transformer fusion → `*.opt.fp32.onnx` (dropped if the cosine gate fails) |
| 3 | `03-Quantize-ONNX.py` | fp16 (DirectML) + int4 MatMulNBits (CUDA/CPU) |
| 4 | `04-Export-Decoder-GGUF-FP16.py` | `language_model.*` → LlamaForCausalLM → fp16 GGUF |
| 5 | `05-Quantize-Decoder-GGUF.py` | `llama-quantize` → q5_k_m |
| 6 | `06-Inference.py` | End-to-end CLI: mel → encoder → CTC → hotwords → LLM → timestamps |

## Public API (Runtime)

```python
from glm_asr_ctc.engine import ASREngineConfig, GLMASREngine
```

`glm_asr_ctc/` is a 21-module package; the ones that matter:

| Module | Role |
|---|---|
| `engine.py` | orchestrates encoder / CTC / hotword / LLM |
| `encoder.py` | mel front-end, encoder + projector ONNX sessions |
| `ctc_decoder.py` | CTC greedy/top-k decode — **pure numpy, keep it that way** |
| `llm_decoder.py`, `llama_cpp_bindings.py` | GGUF decoder via llama.cpp |
| `hotword/`, `hotword_simple.py` | pypinyin phoneme fuzzy matching |
| `inference.py` | PyTorch reference path — **lazily imported**, not on the ONNX path |

## Invariants — do not "fix" these

1. **The projector eats stacked frames.** Encoder gives 1280-d; the projector
   input is 5120 = 1280 × 4. `_stack_frames()` derives the factor from the
   projector's declared input dim. Feeding 1280 raises
   `Got: 1280 Expected: 5120`.
2. **A real `WhisperFeatureExtractor` must be obtained.** The official snapshot
   ships `processor_config.json` but **not** `preprocessor_config.json`, so
   `AutoProcessor.from_pretrained` fails. Three-level fallback is in place; the
   hand-rolled librosa branch is last resort and prints to stderr.
3. **The hand-rolled mel must use Whisper normalization**:
   `log10` → `maximum(x, x.max() - 8.0)` → `(x + 4.0) / 4.0`. Getting this wrong
   yields features at [-0.25, 0.21] instead of [-0.54, 1.46]; the CTC head then
   emits blank on every frame and the transcript is silently empty.
4. **Do not import torch on the ONNX runtime path.** `inference.py` is lazy via
   `__getattr__`; `ctc_decoder.py`'s log-softmax + top-k is numpy.
5. **fp16 conversion must consume the RAW fp32 graph**, not `02-Optimize`
   output — fused `com.microsoft` ops break `convert_float_to_float16`.
6. **`export_config.py` is the single source of paths.** The runtime package
   imports `ONNX_CTC_PATH` / `TOKENS_PATH` / `HOTWORDS_PATH` / `TEST_AUDIO_PATH`
   / `VENV_DIR` from it — removing them breaks the package at import time
   (this happened in commit d94d145 and went unnoticed).

## Conventions

- Filenames: `<Stem>.<precision>.onnx`, precision ∈ `fp32 | opt.fp32 | fp16 | q4`.
- `model/` is gitignored except `tokens*.txt` and `preprocessor*.json`.
- **Verify before claiming done.** `python 06-Inference.py input.mp3` must print
  a non-empty `[CTC first-pass]` line. An empty transcript is the signature of
  invariants 2/3 above and does not raise.
