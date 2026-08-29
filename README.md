# GLM-ASR-CTC-GGUF

Export and run a **frozen GLM-ASR-Nano encoder + our CTC head**. Official encoder/decoder stay on Hugging Face; this repo is the conversion scripts and runtime.

## Weights

| What | Where |
|---|---|
| Official encoder / LLM | [`zai-org/GLM-ASR-Nano-2512`](https://huggingface.co/zai-org/GLM-ASR-Nano-2512) |
| Our CTC head (safetensors, step 134140) | [`JazerJu/glm-asr-ctc`](https://huggingface.co/JazerJu/glm-asr-ctc) |
| Ready-to-bench int4 ONNX | [`JazerJu/glm-asr-ctc-bench`](https://huggingface.co/JazerJu/glm-asr-ctc-bench) |

Do **not** vendor official safetensors here. Conversion reads the official repo + `ctc_head.safetensors`.

## Export pipeline (numbered, each step self-contained)

```bash
python 01-Export-Encoder-ONNX.py    # official encoder/projector -> fp32 ONNX (gate: internal)
python 02-Export-CTC-ONNX.py        # our CTC head (HF safetensors) -> fp32 ONNX + tokens (gate: cosine >= 0.9999)
python 03-Quantize-CTC-Int4.py --input model/GLM-ASR-CTC-Final134k.fp32.onnx --output model/GLM-ASR-CTC-Final134k.q4.onnx
python 06-Export-Decoder-GGUF.py    # official LLM -> q5_k_m GGUF (needs llama.cpp convert script)

# Windows iGPU / DirectML extras:
python 04-Optimize-ONNX.py          # bert fusion on fp32 (gated; skips on failure)
python 05-To-FP16.py                # fp16 from RAW fp32 (DML has no MatMulNBits)
```

Env overrides: `GLM_ASR_MODEL_DIR`, `GLM_CTC_HEAD_DIR` point at local copies of the HF repos; `LLAMA_CPP_DIR` at a llama.cpp checkout.

## Infer

```bash
python main.py clip.wav
```

CapsWriter: `model_type = 'glm_asr_ctc'`.
