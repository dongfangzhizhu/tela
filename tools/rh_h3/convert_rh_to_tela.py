"""Convert the RH-H3-Infinite NVFP4-RHT16 single file into a tela self-contained INT4 checkpoint.

Route C (offline conversion, M2):
  RH ``rh_h3_infinite_exp4c_g080_nvfp4.safetensors`` (NVFP4, per-16-block FP8 scales,
  RHT16-rotated weights) -> tela ``tela_w4a4_v1`` (INT4 two's-complement group-256
  scales, WHT256 domain, rank-32 residual LoRA, optional SmoothQuant smoothing).

Key mapping (validated against tela's own minimax-h3-*-int4 checkpoints, cos >= 0.98):
  blocks.N.wqkv  -> blocks.N.attn.qkv_proj   (same q,k,v row order)
  blocks.N.wo    -> blocks.N.attn.out_proj   (same)
  blocks.N.wup   -> blocks.N.mlp.fc1         (RH [val,gate] -> tela [gate,val], halves swapped)
  blocks.N.wdown -> blocks.N.mlp.fc2         (same)
  every other RH key (norms, adaln, token_refiner, projections, rope, table)
                 -> model.diffusion_model.<same key> with tela's canonical dtypes.

Usage:
  python tools/rh_h3/convert_rh_to_tela.py \
      --src  D:/AI/convert/RH-H3-Infinite/models/rh_h3_infinite_exp4c_g080_nvfp4.safetensors \
      --out  D:/AI/convert/RH-H3-Infinite/converted/rh_h3_infinite_exp4c_g080_tela_w4a8.safetensors \
      [--rank 32] [--blocks 0-49] [--stats-only]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rh_h3.rh_nvfp4 import TensorStore  # noqa: E402
from rh_h3.tela_w4a4 import bf16_from_f32, quantize_tela_int4  # noqa: E402

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

LINEAR_MAP = [
    ("wqkv", "attn.qkv_proj", False),
    ("wo", "attn.out_proj", False),
    ("wup", "mlp.fc1", True),
    ("wdown", "mlp.fc2", False),
]
LINEAR_TENSORS = ["q_weight", "w_scale", "lora_up", "lora_down", "smooth_scale"]
BLOCK_RE = re.compile(r"^blocks\.(\d+)\.(wqkv|wup|wo|wdown)\.(q|sf|sg)$")


def out_name_for_nonblock(rh_key: str) -> str:
    return "model.diffusion_model." + rh_key


def out_dtype_for_nonblock(rh_key: str, rh_dtype: str) -> str:
    if rh_key.endswith(".adaln_proj.linear.weight"):
        return "BF16"  # RH stores F16; tela canonical stores BF16
    if rh_key.endswith(".adaln_proj.linear.bias"):
        return "F16"
    if rh_key in ("adaln_t_table", "rope.inv_freq") or rh_key.endswith(".bias"):
        return rh_dtype
    if rh_dtype == "F32":  # video_patch_proj.weight, audio_patch_proj.weight, final_layer.*.weight
        return "BF16"
    return rh_dtype


def convert_nonblock_array(st: TensorStore, rh_key: str, out_dtype: str) -> np.ndarray:
    info = st.header[rh_key]
    if out_dtype == info["dtype"]:
        return st.raw(rh_key)
    a = st.f32(rh_key)
    if out_dtype == "BF16":
        return bf16_from_f32(a)
    if out_dtype == "F16":
        return a.astype(np.float16)
    if out_dtype == "F32":
        return a.astype(np.float32)
    raise ValueError(f"unsupported conversion {info['dtype']} -> {out_dtype} for {rh_key}")


class StreamSafetensorsWriter:
    """Write a safetensors file whose full header is known before any tensor bytes."""

    DTYPE_SIZE = {"F32": 4, "F16": 2, "BF16": 2, "U8": 1, "I8": 1, "U16": 2, "I16": 2, "I32": 4, "I64": 8}

    def __init__(self, path: str | Path, entries: list[tuple[str, str, tuple[int, ...], dict]], metadata: dict[str, str]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        header: dict[str, object] = {"__metadata__": {k: str(v) for k, v in metadata.items()}}
        off = 0
        self.plan: list[tuple[str, str, tuple[int, ...], int, int, dict]] = []
        for name, dtype, shape, extra in entries:
            n = int(np.prod(shape)) if shape else 1
            nbytes = n * self.DTYPE_SIZE[dtype]
            header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + nbytes]}
            self.plan.append((name, dtype, tuple(shape), off, off + nbytes, extra))
            off += nbytes
        self.total_bytes = off
        self._idx = 0
        raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (-len(raw)) % 8
        raw += b" " * pad
        self._f = open(self.path, "wb")
        self._f.write(len(raw).to_bytes(8, "little"))
        self._f.write(raw)
        self._written = 0

    @property
    def next_entry(self):
        return self.plan[self._idx]

    def write(self, name: str, arr: np.ndarray) -> None:
        ename, dtype, shape, start, end, _ = self.plan[self._idx]
        assert name == ename, f"write order mismatch: {name} != {ename}"
        assert tuple(arr.shape) == shape, f"{name}: shape {arr.shape} != {shape}"
        if dtype == "F16":
            if arr.dtype in (np.uint16, np.int16):
                arr = arr.view(np.float16)  # raw fp16 bit patterns
            b = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        elif dtype == "BF16":
            b = np.ascontiguousarray(arr, dtype="<u2").tobytes()
        elif dtype == "U8":
            b = np.ascontiguousarray(arr, dtype=np.uint8).tobytes()
        elif dtype == "F32":
            b = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        else:
            raise ValueError(dtype)
        assert len(b) == end - start, f"{name}: {len(b)} != {end - start}"
        self._f.write(b)
        self._written += len(b)
        self._idx += 1

    def close(self) -> None:
        assert self._idx == len(self.plan), f"wrote {self._idx}/{len(self.plan)} tensors"
        assert self._written == self.total_bytes
        self._f.close()


def parse_blocks(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"D:/AI/convert/RH-H3-Infinite/models/rh_h3_infinite_exp4c_g080_nvfp4.safetensors")
    ap.add_argument("--out", default=r"D:/AI/convert/RH-H3-Infinite/converted/rh_h3_infinite_exp4c_g080_tela_w4a8.safetensors")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--blocks", default="0-49")
    ap.add_argument("--stats-only", action="store_true")
    args = ap.parse_args()

    st = TensorStore(args.src)
    blocks_to_do = parse_blocks(args.blocks)
    assert st.meta.get("do_rht", "true") == "true"
    assert st.meta.get("wqkv_order") == "q,k,v" and st.meta.get("wup_order") == "val,gate"

    # ---- entry plan -------------------------------------------------------------
    all_keys = list(st.header.keys())
    top_nonlinear = sorted(k for k in all_keys if not k.startswith("blocks."))
    entries: list[tuple[str, str, tuple[int, ...], dict]] = []
    for k in top_nonlinear:
        info = st.header[k]
        odt = out_dtype_for_nonblock(k, info["dtype"])
        entries.append((out_name_for_nonblock(k), odt, tuple(info["shape"]), {"src": k}))

    for b in blocks_to_do:
        for rhn, tkey, swap in LINEAR_MAP:
            rows = st.header[f"blocks.{b}.{rhn}.q"]["shape"][0]
            cols = st.header[f"blocks.{b}.{rhn}.q"]["shape"][1] * 2
            base = f"blocks.{b}.{tkey}"
            entries.append((base + ".q_weight", "U8", (rows, cols // 2), {"lin": (b, rhn, swap)}))
            entries.append((base + ".w_scale", "F16", (rows, cols // 256), {"lin": (b, rhn, swap)}))
            rank_w = args.rank if args.rank >= 8 else 8
            entries.append((base + ".lora_up", "BF16", (rows, rank_w), {"lin": (b, rhn, swap)}))
            entries.append((base + ".lora_down", "BF16", (rank_w, cols), {"lin": (b, rhn, swap)}))
            entries.append((base + ".smooth_scale", "BF16", (cols,), {"lin": (b, rhn, swap)}))
        for k in sorted(k for k in all_keys if k.startswith(f"blocks.{b}.") and not BLOCK_RE.match(k)):
            info = st.header[k]
            odt = out_dtype_for_nonblock(k, info["dtype"])
            entries.append((out_name_for_nonblock(k), odt, tuple(info["shape"]), {"src": k}))

    metadata = {
        "format": "tela_w4a4_v1",
        "self_contained": "true",
        "group_size": "256",
        "hadamard": "walsh",
        "rank": str(args.rank if args.rank >= 8 else 8),
        "calibrator": "rh_h3_nvfp4_rht16_requant",
        "smooth_stat": "none",
        "symmetric_7": "False",
        "tela.schema": "1",
        "tela.family": "h3",
        "tela.role": "dit",
        "tela.quant.format": "tela_w4a4_v1",
        "tela.quant.self_contained": "true",
        "tela.quant.group_size": "256",
        "tela.quant.hadamard": "walsh",
        "tela.quant.rank": str(args.rank if args.rank >= 8 else 8),
        "rh.source": Path(args.src).name,
        "rh.format": str(st.meta.get("format", "")),
        "rh.release_id": str(st.meta.get("release_id", "")),
    }

    print(f"plan: {len(entries)} tensors, "
          f"{sum(int(np.prod(e[2])) * StreamSafetensorsWriter.DTYPE_SIZE[e[1]] for e in entries) / 1e9:.2f} GB", flush=True)
    if args.stats_only:
        return 0

    writer = StreamSafetensorsWriter(args.out + ".part", entries, metadata)
    t_start = time.time()
    pending: dict[str, np.ndarray] = {}
    current_lin = None
    rel_errs: list[float] = []

    def materialize_linear(key: tuple[int, str, bool]):
        blk, rhn, swap = key
        w = st.decode_linear(f"blocks.{blk}.{rhn}")
        if swap:
            h = w.shape[0] // 2
            w = np.ascontiguousarray(np.concatenate([w[h:], w[:h]], axis=0))
        W = torch.from_numpy(w).cuda() if (torch is not None and torch.cuda.is_available()) else w
        r = quantize_tela_int4(W, smooth=None, group=256, rank=args.rank if args.rank >= 8 else 0)
        del W
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        rel = float(r.pop("rel_err"))
        rel_errs.append(rel)
        out = {
            "q_weight": r["q_weight"].numpy().astype(np.uint8),
            "w_scale": r["w_scale"].float().numpy().astype(np.float16),
            "lora_up": bf16_from_f32(r["lora_up"].float().numpy()),
            "lora_down": bf16_from_f32(r["lora_down"].float().numpy()),
            "smooth_scale": bf16_from_f32(r["smooth_scale"].float().numpy()),
        }
        return out, rel

    n_lin = 0
    for i in range(len(entries)):
        name, dtype, shape, _start, _end, extra = writer.next_entry
        if "src" in extra:
            arr = convert_nonblock_array(st, extra["src"], dtype)
            writer.write(name, arr)
        else:
            lk = extra["lin"]
            if lk != current_lin:
                t0 = time.time()
                pending, rel = materialize_linear(lk)
                current_lin = lk
                n_lin += 1
                print(f"[{n_lin:3d}/{(len(blocks_to_do) * 4)}] blocks.{lk[0]}.{lk[1]:5s} -> {name.rsplit('.', 1)[0]}  rel_err={rel:.4f}  ({time.time() - t0:.1f}s, total {time.time() - t_start:.0f}s)", flush=True)
            suffix = name.rsplit(".", 1)[1]
            writer.write(name, pending.pop(suffix))
        if (i & 255) == 0 and i:
            print(f"  ... {i}/{len(entries)} tensors, {writer._written / 1e9:.2f} GB written", flush=True)

    writer.close()
    st.close()
    Path(args.out + ".part").replace(args.out)
    print(f"done: {args.out}  ({writer.total_bytes / 1e9:.2f} GB) in {time.time() - t_start:.1f}s")
    print(f"relative weight error: mean={np.mean(rel_errs):.4f} min={np.min(rel_errs):.4f} max={np.max(rel_errs):.4f} over {len(rel_errs)} linears")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
