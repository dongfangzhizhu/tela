"""Build a hybrid tela W4A4 checkpoint from two source checkpoints (same key set/shapes).

The quantized layer tensors (q_weight / w_scale / lora_up / lora_down / smooth_scale) come from one
source and every non-quantized tensor (norms, adaln, tables, head, refiner, embeddings) from the other.
Used to localize conversion defects: a hybrid that renders finite latents while the converted file
NaNs points at the tensor group taken from the other source.

Usage:
  python make_hybrid.py --quant-src conv --rest-src ref --out PATH
  python make_hybrid.py --quant-src ref  --rest-src conv --out PATH [--blocks 0-24]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_rh_to_tela import StreamSafetensorsWriter  # noqa: E402

CONV = r"D:/AI/convert/RH-H3-Infinite/converted/rh_h3_infinite_exp4c_g080_tela_w4a8.safetensors"
REF = r"C:/AI_Models/minimaxnative/models/diffusion_models/minimax-h3-fl2va-int4.safetensors"
QUANT_SUFFIX = (".q_weight", ".w_scale", ".lora_up", ".lora_down", ".smooth_scale")
SOURCES = {"conv": CONV, "ref": REF}
TORCH_TO_STR = {torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16", torch.uint8: "U8"}


def key_block(name: str) -> int | None:
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "blocks" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", action="append", default=[],
                    help="extra named source NAME=PATH (e.g. reenc=...safetensors); 'conv'/'ref' exist by default")
    ap.add_argument("--quant-src", required=True)
    ap.add_argument("--rest-src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", default="0-49",
                    help="block range whose quantized tensors follow --quant-src (others follow --rest-src)")
    ap.add_argument("--suffixes", default="q_weight,w_scale,lora_up,lora_down,smooth_scale",
                    help="comma list of quant suffixes that follow --quant-src; the rest follow --rest-src")
    args = ap.parse_args()
    sources = dict(SOURCES)
    for item in args.src:
        name, path = item.split("=", 1)
        sources[name] = path
    lo, hi = (int(x) for x in args.blocks.split("-"))
    suffixes = tuple("." + s.strip() for s in args.suffixes.split(",") if s.strip())
    torch.set_grad_enabled(False)

    srcs = {k: safe_open(v, framework="pt", device="cpu") for k, v in sources.items()}
    base = srcs["ref"]
    keys = list(base.keys())
    entries = []
    pick: list[tuple[str, str, str, tuple[int, ...]]] = []
    for k in keys:
        t = base.get_tensor(k)
        dt = TORCH_TO_STR[t.dtype]
        entries.append((k, dt, tuple(t.shape), {}))
        blk = key_block(k)
        if k.endswith(QUANT_SUFFIX):
            in_suffix = k.endswith(suffixes)
            if in_suffix and blk is not None and lo <= blk <= hi:
                src = args.quant_src
            elif in_suffix and blk is None:
                src = args.quant_src
            else:
                src = args.rest_src
        else:
            src = args.rest_src
        pick.append((k, src, dt, tuple(t.shape)))
    meta = {"format": "tela_w4a4_v1", "self_contained": "true", "group_size": "256", "rank": "32",
            "hadamard": "walsh", "smooth_stat": "none", "calibrator": "hybrid_diag",
            "hybrid.quant_src": args.quant_src, "hybrid.rest_src": args.rest_src, "hybrid.blocks": args.blocks,
            "hybrid.suffixes": ",".join(suffixes)}
    out = Path(args.out)
    tmp = out.with_suffix(out.suffix + ".part")
    w = StreamSafetensorsWriter(tmp, entries, meta)
    for k, src, dt, shape in pick:
        t = srcs[src].get_tensor(k)
        if dt == "U8":
            arr = t.contiguous().numpy()
        elif dt == "F32":
            arr = t.contiguous().numpy()
        else:  # F16 / BF16 -> raw 16-bit words
            arr = t.contiguous().view(torch.uint16).numpy()
        w.write(k, arr)
    w.close()
    tmp.replace(out)
    counts = {}
    for k, src, _, _ in pick:
        counts[src] = counts.get(src, 0) + 1
    print(json.dumps({"out": str(out), "bytes": out.stat().st_size, "counts": counts}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
