import json
import os
import shutil
import subprocess
import sys

import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.dirname(__file__))
from export_config import (
    CONVERT_HF_TO_GGUF,
    DECODER_GGUF_FP16,
    DECODER_HF_DIR,
    glm_asr_model_dir,
)


def main():
    print("\n[Step 04] Exporting GLM-ASR Decoder GGUF FP16...")

    hf_safetensors = DECODER_HF_DIR / "model.safetensors"

    if hf_safetensors.exists():
        print(f"HF model already exists at {hf_safetensors}. Skipping extraction.")
    else:
        print("Loading GLM-ASR model.safetensors...")
        source = str(glm_asr_model_dir() / "model.safetensors")
        full_state = load_file(source)

        llm_weights = {}
        for key, val in full_state.items():
            if key.startswith("language_model."):
                llm_weights[key[len("language_model."):]] = val

        print(f"Extracted {len(llm_weights)} decoder weight keys.")
        del full_state

        from transformers import LlamaConfig, LlamaForCausalLM

        with open(glm_asr_model_dir() / "config.json", encoding="utf-8") as f:
            config_full = json.load(f)

        text_cfg = config_full["text_config"]
        config = LlamaConfig(**text_cfg)
        model = LlamaForCausalLM(config)
        model.load_state_dict(llm_weights, strict=True)

        DECODER_HF_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(DECODER_HF_DIR, safe_serialization=True)

        for fname in ("tokenizer.json", "tokenizer_config.json",
                      "generation_config.json"):
            src = glm_asr_model_dir() / fname
            dst = DECODER_HF_DIR / fname
            if src.exists():
                shutil.copy(src, dst)

        print(f"HF model saved to {DECODER_HF_DIR}")

    if not CONVERT_HF_TO_GGUF.exists():
        print(f"ERROR: convert_hf_to_gguf.py not found at {CONVERT_HF_TO_GGUF}")
        return

    print(f"\nConverting to FP16 GGUF: {DECODER_GGUF_FP16} ...")
    cmd = [
        sys.executable, str(CONVERT_HF_TO_GGUF),
        str(DECODER_HF_DIR),
        "--outfile", str(DECODER_GGUF_FP16),
        "--outtype", "f16",
    ]
    subprocess.run(cmd, check=True)
    print(f"DONE: {DECODER_GGUF_FP16}")


if __name__ == "__main__":
    main()
