"""Decode the RH-H3-Infinite NVFP4-RHT16 single file into a tela-readable BF16 source checkpoint.

The decoded weights are the exact dequantized NVFP4 weights (no requantization); they can be
fed to ``tela quantize --format int4 --act-scales <h3-act-scales.safetensors>`` so tela's own
calibrator (SmoothQuant + HSVDQuant DiagGPTQ + rank-32 residual) produces the final W4A4 file.

Usage:
  python tools/rh_h3/build_bf16_from_rh.py \
      [--src D:/AI/convert/RH-H3-Infinite/models/rh_h3_infinite_exp4c_g080_nvfp4.safetensors] \
      [--out D:/AI/convert/RH-H3-Infinite/converted/rh_h3_infinite_exp4c_g080_bf16.safetensors]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rh_h3.convert_rh_to_tela import (  # noqa: E402
    BLOCK_RE,
    LINEAR_MAP,
    StreamSafetensorsWriter,
    convert_nonblock_array,
    out_dtype_for_nonblock,
    out_name_for_nonblock,
)
from rh_h3.rh_nvfp4 import TensorStore  # noqa: E402
from rh_h3.tela_w4a4 import bf16_from_f32  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"D:/AI/convert/RH-H3-Infinite/models/rh_h3_infinite_exp4c_g080_nvfp4.safetensors")
    ap.add_argument("--out", default=r"D:/AI/convert/RH-H3-Infinite/converted/rh_h3_infinite_exp4c_g080_bf16.safetensors")
    ap.add_argument("--blocks", default="0-49")
    args = ap.parse_args()

    st = TensorStore(args.src)
    blocks = list(range(50))
    if args.blocks != "0-49":
        blocks = []
        for part in args.blocks.split(","):
            if "-" in part:
                a, b = part.split("-")
                blocks.extend(range(int(a), int(b) + 1))
            else:
                blocks.append(int(part))

    all_keys = list(st.header.keys())
    entries: list[tuple[str, str, tuple[int, ...], dict]] = []
    for k in sorted(k for k in all_keys if not k.startswith("blocks.")):
        info = st.header[k]
        odt = out_dtype_for_nonblock(k, info["dtype"])
        entries.append((out_name_for_nonblock(k), odt, tuple(info["shape"]), {"src": k}))
    for b in blocks:
        for k in sorted(k for k in all_keys if k.startswith(f"blocks.{b}.") and not BLOCK_RE.match(k)):
            info = st.header[k]
            odt = out_dtype_for_nonblock(k, info["dtype"])
            entries.append((out_name_for_nonblock(k), odt, tuple(info["shape"]), {"src": k}))
        for rhn, tkey, swap in LINEAR_MAP:
            qshape = st.header[f"blocks.{b}.{rhn}.q"]["shape"]
            rows, cols = qshape[0], qshape[1] * 2
            entries.append((f"model.diffusion_model.blocks.{b}.{tkey}.weight", "BF16", (rows, cols),
                            {"lin": (b, rhn, swap)}))

    metadata = {"format": "pt", "tela.family": "h3", "tela.role": "dit",
                "rh.source": Path(args.src).name, "rh.format": str(st.meta.get("format", "")),
                "source": "rh_h3_nvfp4_rht16_decode"}
    total_bytes = sum(int(np.prod(e[2])) * StreamSafetensorsWriter.DTYPE_SIZE[e[1]] for e in entries)
    print(f"plan: {len(entries)} tensors, {total_bytes / 1e9:.2f} GB", flush=True)

    writer = StreamSafetensorsWriter(args.out + ".part", entries, metadata)
    t0 = time.time()
    pending: dict[str, np.ndarray] = {}
    current_lin = None
    n_lin = 0
    for i in range(len(entries)):
        name, dtype, shape, _s, _e, extra = writer.next_entry
        if "src" in extra:
            arr = convert_nonblock_array(st, extra["src"], dtype)
            writer.write(name, arr)
        else:
            lk = extra["lin"]
            if lk != current_lin:
                t_lin = time.time()
                blk, rhn, swap = lk
                w = st.decode_linear(f"blocks.{blk}.{rhn}")
                if swap:
                    h = w.shape[0] // 2
                    w = np.ascontiguousarray(np.concatenate([w[h:], w[:h]], axis=0))
                pending["weight"] = bf16_from_f32(w)
                del w
                current_lin = lk
                n_lin += 1
                if n_lin % 10 == 0 or n_lin == 1:
                    print(f"[{n_lin:3d}/{len(blocks) * 4}] {name}  ({time.time() - t_lin:.1f}s, total {time.time() - t0:.0f}s)",
                          flush=True)
            writer.write(name, pending.pop("weight"))
    writer.close()
    st.close()
    Path(args.out + ".part").replace(args.out)
    print(f"done: {args.out} ({writer.total_bytes / 1e9:.2f} GB) in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
