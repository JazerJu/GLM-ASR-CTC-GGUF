# GLM-ASR-CTC-GGUF

Export and run a **frozen GLM-ASR-Nano encoder + our CTC head**. Official encoder/decoder stay on Hugging Face; this repo is the conversion scripts and runtime.

## Weights

| What | Where |
|---|---|
| Official encoder / LLM | [`zai-org/GLM-ASR-Nano-2512`](https://huggingface.co/zai-org/GLM-ASR-Nano-2512) |
| Our CTC head (safetensors, step 134140) | [`JazerJu/glm-asr-ctc`](https://huggingface.co/JazerJu/glm-asr-ctc) |
| Ready-to-bench int4 ONNX | [`JazerJu/glm-asr-ctc-bench`](https://huggingface.co/JazerJu/glm-asr-ctc-bench) |

Do **not** vendor official safetensors here. Conversion reads the official repo + `ctc_head.safetensors`.

## Export

```bash
# 1. encoder / projector ONNX  2. CTC ONNX from our head  3. int4  4. decoder GGUF q5_k_m
python 02-Export-Encoder-ONNX.py
python 01b-Export-CTC-ONNX-Phase2.py --ckpt path/to/aligned.pt   # or load HF safetensors
python 01c-Quantize-CTC-Int4.py
python 04-Export-Decoder-GGUF-FP16.py
```

## Infer

```bash
python main.py clip.wav
```

CapsWriter: `model_type = 'glm_asr_ctc'`.
