"""Verify a converted tela W4A4 checkpoint against the RH NVFP4-RHT16 source.

Reads each requested block linear from the converted checkpoint, reconstructs the effective
weight with tela's runtime math (FWHT-256 / 16, per-row group-256 fp16 scale, smooth divide,
low-rank residual), and compares it to the RH decoded weight (with the wup half-swap applied).

Usage:
  python verify_conversion.py [--conv PATH] [--rh PATH] [--blocks 0,24,25,49 | all]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rh_nvfp4 as R  # noqa: E402
import tela_w4a4 as T  # noqa: E402

DEFAULT_CONV = r"D:/AI/convert/RH-H3-Infinite/converted/rh_h3_infinite_exp4c_g080_tela_w4a8.safetensors"
DEFAULT_RH = r"D:/AI/convert/RH-H3-Infinite/models/rh_h3_infinite_exp4c_g080_nvfp4.safetensors"
LAYERS = [("attn.qkv_proj", "wqkv", False), ("attn.out_proj", "wo", False),
          ("mlp.fc1", "wup", True), ("mlp.fc2", "wdown", False)]


def decode_tela_layer(cv, base: str, check_smooth: bool = True) -> torch.Tensor:
    q = cv.get_tensor(base + ".q_weight")
    ws = cv.get_tensor(base + ".w_scale")
    lu = cv.get_tensor(base + ".lora_up")
    ld = cv.get_tensor(base + ".lora_down")
    sm = cv.get_tensor(base + ".smooth_scale")
    assert q.dtype == torch.uint8 and ws.dtype == torch.float16
    assert lu.dtype == torch.bfloat16 and ld.dtype == torch.bfloat16 and sm.dtype == torch.bfloat16
    rows, cols = q.shape[0], q.shape[1] * 2
    wmax = float(ws.float().abs().max())
    if wmax > 1.0 or wmax < 1e-6:
        raise AssertionError(f"{base}: suspicious w_scale max {wmax} (fp16 bits written as numbers?)")
    qf = q.to(torch.int32)
    nib = torch.empty((rows, cols), dtype=torch.int32)
    nib[:, 0::2] = qf & 0xF
    nib[:, 1::2] = (qf >> 4) & 0xF
    qs = torch.where(nib >= 8, nib - 16, nib).float()
    c = (qs.reshape(rows, cols // 256, 256) * ws.float()[:, :, None]).reshape(rows, cols)
    w = T.fwht256_t(c) * 0.0625
    if check_smooth:
        w = w / sm.float()[None, :]
    return w + lu.float() @ ld.float()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv", default=DEFAULT_CONV)
    ap.add_argument("--rh", default=DEFAULT_RH)
    ap.add_argument("--blocks", default="0,24,25,49")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    cv = safe_open(args.conv, framework="pt", device="cpu")
    st = R.TensorStore(args.rh)
    blocks = list(range(50)) if args.blocks == "all" else [int(x) for x in args.blocks.split(",")]
    rels, coss = [], []
    for b in blocks:
        for pfx, rhn, swap in LAYERS:
            base = f"blocks.{b}.{pfx}"
            w = decode_tela_layer(cv, base)
            ref = st.decode_linear(f"blocks.{b}.{rhn}")
            if swap:
                h = ref.shape[0] // 2
                ref = np.ascontiguousarray(np.concatenate([ref[h:], ref[:h]], axis=0))
            a = torch.from_numpy(ref).float().reshape(-1).double()
            c = w.reshape(-1).double()
            cos = float((a @ c) / (a.norm() * c.norm()))
            rel = float((a - c).norm() / a.norm())
            rels.append(rel)
            coss.append(cos)
            print(f"blocks.{b:2d}.{pfx:13s} rel_rms={rel:.4f} cos={cos:.6f}", flush=True)
    rels_t = np.array(rels)
    print(f"\n{len(rels)} linears: rel_rms mean={rels_t.mean():.4f} max={rels_t.max():.4f} | "
          f"cos min={min(coss):.6f} mean={np.mean(coss):.6f}")
    ok = rels_t.max() < 0.20 and min(coss) > 0.97
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
