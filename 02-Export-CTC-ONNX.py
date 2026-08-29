#!/usr/bin/env python3
"""Export our GLM-ASR CTC head to fp32 ONNX + tokens table.

Weights and config come from the public HF repo (JazerJu/glm-asr-ctc, step
134140); the tokenizer comes from the official zai-org model. Produces
model/GLM-ASR-CTC-Final134k.fp32.onnx and model/tokens-phase2.txt.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from export_config import CTC_HEAD_REPO, EXPORT_DIR, MODEL_ID, resolve_snapshot


class TransformerBlock(nn.Module):
    def __init__(self, hidden_size=512, ffn_hidden=128, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.linear_q = nn.Linear(hidden_size, hidden_size)
        self.linear_k = nn.Linear(hidden_size, hidden_size)
        self.linear_v = nn.Linear(hidden_size, hidden_size)
        self.linear_o = nn.Linear(hidden_size, hidden_size)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.ffn_w1 = nn.Linear(hidden_size, ffn_hidden)
        self.ffn_w2 = nn.Linear(ffn_hidden, hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(0.0)

    def forward(self, x):
        B, T, C = x.shape
        q = self.linear_q(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.linear_k(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.linear_v(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.softmax((q @ k.transpose(-2, -1)) * self.head_dim ** -0.5, dim=-1)
        out = self.linear_o((attn @ v).transpose(1, 2).contiguous().view(B, T, C))
        x = self.norm1(x + out)
        ffn = self.ffn_w2(F.gelu(self.ffn_w1(x)))
        return self.norm2(x + ffn)


class CTCDecoder(nn.Module):
    def __init__(self, encoder_dim=1280, ctc_hidden=512, proj_hidden=2048,
                 num_blocks=5, num_heads=8, ffn_hidden=128,
                 vocab_size=59264, blank_id=59263):
        super().__init__()
        self.blank_id = blank_id
        self.linear1 = nn.Linear(encoder_dim, proj_hidden)
        self.linear2 = nn.Linear(proj_hidden, ctc_hidden)
        self.blocks = nn.ModuleList([
            TransformerBlock(ctc_hidden, ffn_hidden, num_heads)
            for _ in range(num_blocks)
        ])
        self.layer_norm = nn.LayerNorm(ctc_hidden)
        self.ctc_lo = nn.Linear(ctc_hidden, vocab_size)

    def forward(self, encoder_out):
        x = F.gelu(self.linear1(encoder_out))
        x = F.gelu(self.linear2(x))
        for block in self.blocks:
            x = block(x)
        return self.ctc_lo(self.layer_norm(x))


def write_token_table(tokenizer, vocab_size, blank_id, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for idx in range(vocab_size):
            if idx == blank_id:
                token_text = "<blank>"
            else:
                # decode() strips BPE pseudo-space prefixes (Ġ), giving the surface
                # form wanted when concatenating CTC output into a transcript.
                token_text = tokenizer.decode([idx], skip_special_tokens=False)
                if token_text == "":
                    raw = tokenizer.convert_ids_to_tokens(idx)
                    token_text = raw if raw is not None else ""
            f.write(f"{json.dumps(token_text, ensure_ascii=False)}\t{idx}\n")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--head-dir", type=Path, default=None,
                   help="local dir with ctc_head.safetensors + config.json "
                        "(default: HF snapshot of " + CTC_HEAD_REPO + ")")
    p.add_argument("--output-onnx", type=Path,
                   default=EXPORT_DIR / "GLM-ASR-CTC-Final134k.fp32.onnx")
    p.add_argument("--output-tokens", type=Path,
                   default=EXPORT_DIR / "tokens-phase2.txt")
    args = p.parse_args()

    head_dir = args.head_dir or resolve_snapshot(CTC_HEAD_REPO, "GLM_CTC_HEAD_DIR")
    cfg = json.loads((head_dir / "config.json").read_text())
    head = CTCDecoder(
        encoder_dim=cfg["encoder_dim"], ctc_hidden=cfg["ctc_hidden"],
        proj_hidden=cfg["proj_hidden"], num_blocks=cfg["num_blocks"],
        num_heads=cfg.get("num_heads", 8), ffn_hidden=cfg.get("ffn_hidden", 128),
        vocab_size=cfg["vocab_size"], blank_id=cfg.get("blank_id", cfg["vocab_size"] - 1),
    )
    sd = load_file(str(head_dir / "ctc_head.safetensors"))
    head.load_state_dict(sd, strict=True)
    head.eval()
    print(f"loaded head: step {cfg.get('global_step')}, {sum(v.numel() for v in sd.values())/1e6:.1f}M params")

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 200, cfg["encoder_dim"])
    with torch.no_grad():
        torch.onnx.export(
            head, (dummy,), str(args.output_onnx),
            input_names=["enc_output"], output_names=["logits"],
            dynamic_axes={"enc_output": {0: "batch", 1: "time"}, "logits": {0: "batch", 1: "time"}},
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
    print(f"exported {args.output_onnx.name} ({args.output_onnx.stat().st_size/2**20:.1f} MiB)")

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(resolve_snapshot(MODEL_ID, "GLM_ASR_MODEL_DIR")),
                                        trust_remote_code=True)
    write_token_table(tok, cfg["vocab_size"], head.blank_id, args.output_tokens)
    print(f"tokens -> {args.output_tokens}")

    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(str(args.output_onnx), providers=["CPUExecutionProvider"])
    ok = True
    for T in (65, 156, 325):
        x = torch.randn(1, T, cfg["encoder_dim"])
        with torch.no_grad():
            ref = head(x).numpy()
        hyp = sess.run(None, {"enc_output": x.numpy()})[0]
        cos = float(ref.ravel() @ hyp.ravel() / (np.linalg.norm(ref) * np.linalg.norm(hyp)))
        gate = cos >= 0.9999
        ok &= gate
        print(f"T={T:4d}  cosine={cos:.7f}  {'PASS' if gate else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
