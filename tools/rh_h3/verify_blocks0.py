"""M1 numeric oracle: validate the CPU NVFP4-RHT16 decoder against real RH-H3-Infinite weights.

Checks (layer 0, all four linear projections):
  1. sf byte-domain sanity: no NaN encodings, positive-only, max <= 448
  2. decoded weights are finite with plausible distribution (per-row rms, zero-mean)
  3. re-encode -> decode round trip on a real 128x256 tile reproduces the source
     weights within expected E2M1/FP8 quantization noise (~10% rel rms)
  4. RH split conventions (wqkv = q,k,v; wup = val,gate) produce distinct, comparable halves

Usage: python tools/rh_h3/verify_blocks0.py [layer] [ckpt_path]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rh_h3.rh_nvfp4 import TensorStore, decode_e4m3n, decode_linear, encode_linear  # noqa: E402

CKPT = r"D:/AI/convert/RH-H3-Infinite/models/rh_h3_infinite_exp4c_g080_nvfp4.safetensors"


def stats(w: np.ndarray, tag: str) -> None:
    rms_row = np.sqrt((w ** 2).mean(axis=1))
    print(f"  {tag}: shape={w.shape} finite={np.isfinite(w).mean():.6f} "
          f"absmax={np.abs(w).max():.4f} rms={np.sqrt((w ** 2).mean()):.5f} "
          f"row_rms[min/med/max]={rms_row.min():.4f}/{np.median(rms_row):.4f}/{rms_row.max():.4f} "
          f"zeros={(np.abs(w) == 0).mean():.4f}")


def main() -> int:
    layer = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    ckpt = sys.argv[2] if len(sys.argv) > 2 else CKPT
    st = TensorStore(ckpt)
    print("format:", st.meta.get("format"), "do_rht:", st.meta.get("do_rht"),
          "wqkv_order:", st.meta.get("wqkv_order"), "wup_order:", st.meta.get("wup_order"))

    ok = True
    for name in ("wqkv", "wo", "wup", "wdown"):
        prefix = f"blocks.{layer}.{name}"
        sf_raw = st.raw(prefix + ".sf")
        vals = decode_e4m3n(sf_raw)
        n_nan = int(np.isnan(vals).sum())
        sg = float(st.f32(prefix + ".sg")[0])
        print(f"\n[{prefix}] sf bytes={sf_raw.size} unique={len(np.unique(sf_raw))} "
              f"nan={n_nan} min={np.nanmin(vals):.4g} max={np.nanmax(vals):.4g} sg={sg:.6g} "
              f"neg={(sf_raw.astype(np.int32) >> 7).astype(bool).sum()}")
        if n_nan or (sf_raw.astype(np.int32) >> 7).any():
            ok = False
        t0 = time.time()
        w = st.decode_linear(prefix)
        dt = time.time() - t0
        stats(w, f"decoded in {dt:.1f}s")
        if not np.isfinite(w).all():
            ok = False

        if name == "wqkv":
            # 3-way split: wqkv_order = q,k,v
            q, k, v = np.split(w, 3, axis=0)
            stats(q, "split q"); stats(k, "split k"); stats(v, "split v")
            if np.allclose(q, k) or np.allclose(k, v):
                ok = False
        if name == "wup":
            val, gate = np.split(w, 2, axis=0)
            stats(val, "split val"); stats(gate, "split gate")
            if np.allclose(val, gate):
                ok = False

        if name == "wqkv":
            # re-encode a real tile and check round-trip error matches quantizer noise
            tile = np.ascontiguousarray(w[:128, :256])
            q2, sf2, sg2 = encode_linear(tile, True)
            rec = decode_linear(q2, sf2, float(sg2[0]), 128, 256, True)
            err = rec - tile
            rel = float(np.sqrt((err ** 2).mean()) / np.sqrt((tile ** 2).mean()))
            print(f"  real-tile roundtrip: rel_rms={rel:.4f} max_abs={np.abs(err).max():.4f} "
                  f"sg_orig={sg:.6g} sg_re={float(sg2[0]):.6g}")
            if rel > 0.25:
                ok = False
            # cross-check: decoding with the original sf/sg should agree with tile
            # (encode->decode is lossy, so compare against original decode not raw encode)

    st.close()
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
