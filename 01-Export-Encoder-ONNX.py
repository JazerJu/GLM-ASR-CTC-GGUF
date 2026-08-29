import os
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoProcessor

sys.path.insert(0, os.path.dirname(__file__))
from export_config import EXPORT_DIR, glm_asr_model_dir

ONNX_ENCODER = EXPORT_DIR / "GLM-ASR-Encoder.fp32.onnx"
ONNX_PROJECTOR = EXPORT_DIR / "GLM-ASR-Projector.fp16.onnx"


class AudioTowerOnly(torch.nn.Module):
    def __init__(self, audio_tower):
        super().__init__()
        self.audio_tower = audio_tower

    def forward(self, input_features):
        return self.audio_tower(input_features).last_hidden_state


class ProjectorOnly(torch.nn.Module):
    def __init__(self, projector, intermediate_size):
        super().__init__()
        self.projector = projector
        self.intermediate_size = intermediate_size

    def forward(self, hidden_states):
        b = hidden_states.shape[0]
        x = hidden_states.reshape(b, -1, self.intermediate_size)
        return self.projector(x)


def main():
    print("\n[Export] GLM-ASR Encoder + Projector → separate ONNX files...")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    processor = AutoProcessor.from_pretrained(
        str(glm_asr_model_dir()), trust_remote_code=True, local_files_only=True
    )
    feature_extractor = processor.feature_extractor

    dummy_audio = np.zeros(16000 * 5, dtype=np.float32)
    dummy_features = feature_extractor(
        dummy_audio, sampling_rate=16000, return_tensors="pt"
    ).input_features
    print(f"  input_features shape: {dummy_features.shape}")

    model = AutoModel.from_pretrained(
        str(glm_asr_model_dir()),
        trust_remote_code=True,
        torch_dtype=torch.float32,
        local_files_only=True,
        attn_implementation="eager",
    ).eval()
    for param in model.parameters():
        param.requires_grad = False

    intermediate_size = model.config.audio_config.intermediate_size
    hidden_size = model.config.audio_config.hidden_size
    print(f"  encoder hidden={hidden_size}, projector in={intermediate_size}")

    encoder_module = AudioTowerOnly(model.audio_tower).eval()
    projector_module = ProjectorOnly(
        model.multi_modal_projector, intermediate_size
    ).half().eval()

    dummy_hidden_fp32 = torch.randn(1, 1500, hidden_size, dtype=torch.float32)
    dummy_hidden_fp16 = torch.randn(1, 375, intermediate_size, dtype=torch.float16)

    print(f"\n  [1/2] Exporting encoder (fp32, dynamo)...")
    with torch.no_grad():
        torch.onnx.export(
            encoder_module,
            (dummy_features,),
            str(ONNX_ENCODER),
            input_names=["input_features"],
            output_names=["enc_output"],
            dynamic_axes={
                "input_features": {0: "batch", 2: "time"},
                "enc_output": {0: "batch", 1: "frames"},
            },
            opset_version=18,
            dynamo=True,
        )
    enc_size = ONNX_ENCODER.stat().st_size / 1024 / 1024
    print(f"  encoder: {enc_size:.0f}MB")

    print(f"\n  [2/2] Exporting projector (fp16)...")
    with torch.no_grad():
        torch.onnx.export(
            projector_module,
            (dummy_hidden_fp16,),
            str(ONNX_PROJECTOR),
            input_names=["enc_output"],
            output_names=["audio_embd"],
            dynamic_axes={
                "enc_output": {0: "batch", 1: "frames"},
                "audio_embd": {0: "batch", 1: "frames"},
            },
            opset_version=18,
            dynamo=False,
        )
    proj_size = ONNX_PROJECTOR.stat().st_size / 1024 / 1024
    print(f"  projector: {proj_size:.0f}MB")

    print(f"\n  DONE")


if __name__ == "__main__":
    main()
