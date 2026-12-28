"""Measure conversion fidelity: RH NVFP4-RHT16 weights -> tela INT4 (tela_w4a4_v1) tensors.

Reports relative Frobenius error of reconstructed W vs the decoded RH weight for:
  * smooth=none vs smooth=act (tela h3-act-scales.safetensors, alpha 0.5)
  * rank=0 (zero LoRA) vs rank=32 SVD residual
Usage: python tools/rh_h3/quant_eval.py [layer]
"""

from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rh_h3.rh_nvfp4 import TensorStore  # noqa: E402
from rh_h3.tela_w4a4 import quantize_tela_int4, smooth_from_act_scales, fwht256_t  # noqa: E402

RH_CKPT = r"D:/AI/convert/RH-H3-Infinite/models/rh_h3_infinite_exp4c_g080_nvfp4.safetensors"
ACT_SCALES = r"C:/AI_Models/minimaxnative/assets/h3-act-scales.safetensors"


def load_act_scales(path: str) -> dict[str, np.ndarray]:
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        hdr.pop("__metadata__", None)
        for k, v in hdr.items():
            s, e = v["data_offsets"]
            f.seek(base + s)
            a = np.frombuffer(f.read(e - s), dtype=np.uint16)
            out[k] = (a.astype(np.uint32) << 16).view(np.float32)
    return out


def main() -> None:
    layer = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    st = TensorStore(RH_CKPT)
    acts = load_act_scales(ACT_SCALES)
    # (rh name, tela linear key, swap halves)
    layers = [
        ("wqkv", "attn.qkv_proj", False),
        ("wo", "attn.out_proj", False),
        ("wup", "mlp.fc1", True),
        ("wdown", "mlp.fc2", False),
    ]
    for rhn, tkey, swap in layers:
        w_np = st.decode_linear(f"blocks.{layer}.{rhn}")
        if swap:
            h = w_np.shape[0] // 2
            w_np = np.ascontiguousarray(np.concatenate([w_np[h:], w_np[:h]], axis=0))
        W = torch.from_numpy(w_np).cuda()
        act = acts[f"blocks.{layer}.{tkey}"]
        # sanity: column count matches
        assert act.shape[0] == W.shape[1], (tkey, act.shape, W.shape)
        sm_act = torch.from_numpy(smooth_from_act_scales(act, w_np)).cuda()
        print(f"\nblocks.{layer}.{rhn} -> {tkey}  W={tuple(W.shape)}")
        for tag, sm, rank in (("no-smooth r0 ", None, 0), ("no-smooth r32", None, 32),
                              ("act-smooth r0 ", sm_act, 0), ("act-smooth r32", sm_act, 32)):
            t0 = time.time()
            r = quantize_tela_int4(W, smooth=sm, rank=rank)
            print(f"  {tag}: rel_err={r['rel_err']:.4f}  ({time.time()-t0:.1f}s)")
            del r
        del W, w_np
        torch.cuda.empty_cache()
    st.close()


if __name__ == "__main__":
    main()
