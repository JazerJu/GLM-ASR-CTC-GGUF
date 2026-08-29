#!/usr/bin/env python3
# pyright: reportImplicitRelativeImport=false
"""Export the warmup GLM-ASR character CTC decoder to ONNX."""

import json
import warnings

from export_config import CHECKPOINT_PATH, CHAR_VOCAB_PATH, EXPORT_DIR, ONNX_CTC_PATH, TOKENS_PATH, ensure_cudnn_path

ensure_cudnn_path()

import torch
import torch.nn as nn
import torch.nn.functional as F


warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)


class WarmupCTCDecoder(nn.Module):
    """Warmup CTC head: Linear -> GELU -> Linear -> GELU -> LayerNorm -> Linear."""

    def __init__(self, encoder_dim: int = 1280, proj_hidden: int = 2048, ctc_hidden: int = 512, vocab_size: int = 6857):
        super().__init__()
        self.linear1 = nn.Linear(encoder_dim, proj_hidden)
        self.linear2 = nn.Linear(proj_hidden, ctc_hidden)
        self.layer_norm = nn.LayerNorm(ctc_hidden)
        self.ctc_lo = nn.Linear(ctc_hidden, vocab_size)

    def forward(self, encoder_out: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.linear1(encoder_out))
        x = F.gelu(self.linear2(x))
        x = self.layer_norm(x)
        return self.ctc_lo(x)


def load_char_vocab(path):
    with open(path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    id2token = {idx: token for token, idx in vocab.items()}
    expected = list(range(len(id2token)))
    actual = sorted(id2token)
    if actual != expected:
        raise ValueError(f"Vocabulary IDs must be contiguous 0..{len(id2token)-1}; got gaps")
    if vocab.get("<blank>") != 0:
        raise ValueError("Expected '<blank>' to have token ID 0")
    return vocab, id2token


def write_tokens(id2token, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for idx in sorted(id2token):
            token_json = json.dumps(id2token[idx], ensure_ascii=False)
            f.write(f"{token_json}\t{idx}\n")


def main():
    print("[Step 01] Exporting GLM-ASR warmup CTC decoder ONNX...")
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    vocab, id2token = load_char_vocab(CHAR_VOCAB_PATH)
    write_tokens(id2token, TOKENS_PATH)
    print(f"  Tokens: {len(vocab)} -> {TOKENS_PATH}")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")
    state_dict = checkpoint.get("ctc_decoder", checkpoint)
    ckpt_config = checkpoint.get("config", {})

    model = WarmupCTCDecoder(
        encoder_dim=ckpt_config.get("encoder_dim", 1280),
        proj_hidden=ckpt_config.get("proj_hidden", 2048),
        ctc_hidden=ckpt_config.get("ctc_hidden", 512),
        vocab_size=len(vocab),
    )
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    unexpected_non_blocks = [k for k in unexpected if not k.startswith("blocks.")]
    if missing or unexpected_non_blocks:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected_non_blocks[:10]}")

    ignored_blocks = len([k for k in unexpected if k.startswith("blocks.")])
    if ignored_blocks:
        print(f"  Ignored {ignored_blocks} transformer-block tensors (warmup export uses use_blocks=False).")

    model.eval()
    dummy_encoder_out = torch.randn(1, 100, 1280, dtype=torch.float32)

    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_encoder_out,),
            str(ONNX_CTC_PATH),
            input_names=["enc_output"],
            output_names=["logits"],
            dynamic_axes={
                "enc_output": {0: "batch", 1: "time"},
                "logits": {0: "batch", 1: "time"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    print(f"✅ Export complete: {ONNX_CTC_PATH}")


if __name__ == "__main__":
    main()
