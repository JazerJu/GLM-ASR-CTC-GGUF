#!/usr/bin/env python3
"""Export the Phase-2 GLM-ASR CTC decoder (warmup head + 5 transformer blocks) to ONNX."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

from export_config import EXPORT_DIR, GLM_ASR_MODEL_DIR, MODEL_ID, ensure_cudnn_path

ensure_cudnn_path()

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer


warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)


class TransformerBlock(nn.Module):
    def __init__(self, hidden_size: int = 512, ffn_hidden: int = 128,
                 num_heads: int = 8, dropout: float = 0.0):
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

        # Dropout must exist as a submodule so state_dict keys match the checkpoint 1:1.
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.linear_q(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.linear_k(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.linear_v(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        scale = self.head_dim ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        out = self.linear_o(out)
        x = self.norm1(x + out)

        ffn = F.gelu(self.ffn_w1(x))
        ffn = self.ffn_w2(ffn)
        x = self.norm2(x + ffn)
        return x


class CTCDecoder(nn.Module):
    def __init__(self, encoder_dim: int = 1280, ctc_hidden: int = 512,
                 proj_hidden: int = 2048, num_blocks: int = 5,
                 num_heads: int = 8, ffn_hidden: int = 128,
                 vocab_size: int = 59264, blank_id: int = 59263):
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

    def forward(self, encoder_out: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.linear1(encoder_out))
        x = F.gelu(self.linear2(x))
        for block in self.blocks:
            x = block(x)
        x = self.layer_norm(x)
        return self.ctc_lo(x)


def write_token_table(tokenizer, vocab_size: int, blank_id: int, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for idx in range(vocab_size):
            if idx == blank_id:
                token_text = "<blank>"
            else:
                # decode() strips BPE pseudo-space prefixes (Ġ) and yields the surface
                # form we want when concatenating CTC outputs into a transcript.
                token_text = tokenizer.decode([idx], skip_special_tokens=False)
                if token_text == "":
                    raw = tokenizer.convert_ids_to_tokens(idx)
                    token_text = raw if raw is not None else ""
            f.write(f"{json.dumps(token_text, ensure_ascii=False)}\t{idx}\n")


def parse_args():
    p = argparse.ArgumentParser(description="Export Phase-2 GLM-ASR CTC decoder to ONNX.")
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/data/推理框架/asr-onnx/GLM-ASR-CTC-GGUF/model/ctc-trained/step_20000.pt"),
    )
    p.add_argument(
        "--output-onnx",
        type=Path,
        default=None,
    )
    p.add_argument(
        "--output-tokens",
        type=Path,
        default=EXPORT_DIR / "tokens-phase2.txt",
    )
    p.add_argument(
        "--no-blocks",
        action="store_true",
        help="Skip transformer blocks in the exported graph (warmup-head-only). "
             "Used when the checkpoint's blocks are untrained random init, so a "
             "fair vocab-only comparison against the warmup baseline is possible.",
    )
    p.add_argument(
        "--reuse-tokens",
        type=Path,
        default=None,
        help="Skip GLM tokenizer loading; copy this existing tokens file instead. "
             "Use for char-level checkpoints (e.g. best.pt, warmup_epoch1.pt) where "
             "the vocab is already materialized as model/tokens.txt.",
    )
    p.add_argument(
        "--blank-id",
        type=int,
        default=None,
        help="Override blank_id (some checkpoints don't store it). "
             "Char-level vocab uses 0 (<blank>); BPE uses vocab_size-1.",
    )
    args = p.parse_args()
    if args.output_onnx is None:
        args.output_onnx = EXPORT_DIR / (
            "GLM-ASR-CTC-WarmupBPE.fp32.onnx" if args.no_blocks else "GLM-ASR-CTC-Phase2.fp32.onnx"
        )
    return args


def main() -> int:
    args = parse_args()
    print("[Step 01b] Exporting Phase-2 GLM-ASR CTC decoder ONNX...")
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not args.checkpoint.exists():
        print(f"ERROR: checkpoint not found: {args.checkpoint}", file=sys.stderr)
        return 2

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ckpt_config = checkpoint.get("config", {})
    global_step = checkpoint.get("global_step", "?")
    blank_id = args.blank_id if args.blank_id is not None else checkpoint.get("blank_id", ckpt_config.get("blank_id", 59263))
    state_dict = checkpoint.get("ctc_decoder", checkpoint)

    encoder_dim = ckpt_config.get("encoder_dim", 1280)
    proj_hidden = ckpt_config.get("proj_hidden", 2048)
    ctc_hidden = ckpt_config.get("ctc_hidden", 512)
    num_blocks_ckpt = ckpt_config.get("num_blocks", 5)
    vocab_size = ckpt_config.get("vocab_size", 59264)

    # --no-blocks builds only the warmup head (linear1/2 + LN + ctc_lo) so the
    # exported graph is uncontaminated by untrained random transformer blocks.
    export_num_blocks = 0 if args.no_blocks else num_blocks_ckpt

    print(f"  checkpoint: {args.checkpoint}")
    print(f"  global_step: {global_step}  blank_id: {blank_id}")
    print(f"  config: encoder_dim={encoder_dim} proj_hidden={proj_hidden} "
          f"ctc_hidden={ctc_hidden} num_blocks(ckpt)={num_blocks_ckpt} "
          f"num_blocks(export)={export_num_blocks} vocab_size={vocab_size}")
    if args.no_blocks and num_blocks_ckpt > 0:
        print(f"  --no-blocks: skipping {num_blocks_ckpt} transformer blocks "
              f"(their weights are ignored; only warmup head is exported)")

    model = CTCDecoder(
        encoder_dim=encoder_dim,
        ctc_hidden=ctc_hidden,
        proj_hidden=proj_hidden,
        num_blocks=export_num_blocks,
        ffn_hidden=128,
        num_heads=8,
        vocab_size=vocab_size,
        blank_id=blank_id,
    )
    # strict=False so the 80 block tensors in the checkpoint are silently
    # ignored when --no-blocks is set.
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    ignored_blocks = [k for k in unexpected if k.startswith("blocks.")]
    unexpected_other = [k for k in unexpected if not k.startswith("blocks.")]
    if missing:
        print(f"  MISSING keys: {missing[:5]}{'...' if len(missing) > 5 else ''}", file=sys.stderr)
        return 3
    if unexpected_other:
        print(f"  UNEXPECTED non-block keys: {unexpected_other[:5]}", file=sys.stderr)
        return 3
    if ignored_blocks:
        print(f"  ignored {len(ignored_blocks)} block tensors (expected with --no-blocks)")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  loaded {n_params:,} parameters ({n_params * 4 / 1024 / 1024:.1f} MiB fp32)")
    model.eval()

    if args.reuse_tokens is not None:
        if not args.reuse_tokens.exists():
            print(f"ERROR: --reuse-tokens file not found: {args.reuse_tokens}", file=sys.stderr)
            return 2
        import shutil
        shutil.copyfile(args.reuse_tokens, args.output_tokens)
        print(f"  reused tokens -> {args.output_tokens} (copied from {args.reuse_tokens})")
    else:
        print(f"  loading GLM tokenizer from {GLM_ASR_MODEL_DIR}")
        tokenizer = AutoTokenizer.from_pretrained(
            str(GLM_ASR_MODEL_DIR) if GLM_ASR_MODEL_DIR.exists() else MODEL_ID,
            trust_remote_code=True,
        )
        blank_raw = tokenizer.convert_ids_to_tokens(blank_id) if blank_id < len(tokenizer) else None
        print(f"  tokenizer vocab_size={tokenizer.vocab_size} len={len(tokenizer)}; "
              f"blank_id={blank_id} -> raw={blank_raw!r}")
        write_token_table(tokenizer, vocab_size, blank_id, args.output_tokens)
        print(f"  tokens written -> {args.output_tokens}")

    dummy = torch.randn(1, 100, encoder_dim, dtype=torch.float32)
    print(f"  exporting ONNX -> {args.output_onnx}")
    with torch.no_grad():
        # opset 17 supports layernorm/softmax/matmul/gelu cleanly with constant folding.
        torch.onnx.export(
            model,
            (dummy,),
            str(args.output_onnx),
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

    out_size = args.output_onnx.stat().st_size
    print(f"OK export complete: {args.output_onnx} ({out_size / 1024 / 1024:.1f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
