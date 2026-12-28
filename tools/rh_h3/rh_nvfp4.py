"""CPU decoder for the RH-H3-Infinite single-file NVFP4-RHT16 checkpoint.

Layout matches ``kernels/nvfp4_linear/nvfp4_engine.cu`` (rh_infinite v1.1.0):
  * ``q``  uint8 [N, K/2]: two E2M1 nibbles per byte, low nibble first (v0=even col, v1=odd col)
  * ``sf`` uint8, viewed flat as [N/128, K/64, 512]:
        byte offset = (((m_tile * (K/64) + k_tile) * 32 + row32) * 4 + sub) * 4 + sub_block
        m_tile = row // 128, row_in = row % 128, row32 = row_in % 32, sub = row_in // 32
        k_tile = k_block // 4, sub_block = k_block % 4, k_block = col // 16
  * ``sg`` float32 [1]: global scale; s_glob = amax * (3 if do_rht else 1) / (6 * 448)
  * per-16 block: RHT16 (signed 16-point Walsh-Hadamard, normalized by 0.25 via butterfly)
`decode_tensor(q, sf, sg, rows, cols, do_rht=True)` returns float32 [rows, cols].
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np

E2M1_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def decode_e2m1(nib: np.ndarray) -> np.ndarray:
    sign = (nib >> 3) & 1
    mag = (nib & 7).astype(np.int64)
    val = E2M1_LUT[mag]
    return np.where(sign != 0, -val, val).astype(np.float32)


def decode_e4m3n(b: np.ndarray) -> np.ndarray:
    """Decode float8_e4m3fn bytes (uint8) to float32. e4m3fn: bias 7, max 448 (exp=15,mant=6), NaN = exp=15,mant=7."""
    b = b.astype(np.uint32)
    sign = np.where((b >> 7) & 1, -1.0, 1.0).astype(np.float32)
    exp = ((b >> 3) & 0xF).astype(np.int32)
    mant = (b & 0x7).astype(np.float32)
    normal = (1.0 + mant / 8.0) * np.exp2((exp - 7).astype(np.float32))
    sub = (mant / 8.0) * np.exp2(np.float32(-6.0))
    val = np.where(exp == 0, sub, normal)
    val = np.where((exp == 15) & (mant == 7), np.nan, val)
    return (sign * val).astype(np.float32)


def rht16_matrix() -> np.ndarray:
    """Exact 16x16 transform matrix replicated from nvfp4_quantize_rht16_kernel (DO_RHT=true)."""
    cols = []
    for col in range(16):
        j = np.arange(8)
        v0 = np.zeros(8, dtype=np.float64)
        v1 = np.zeros(8, dtype=np.float64)
        lane, parity = divmod(col, 2)
        (v0 if parity == 0 else v1)[lane] = 1.0
        s0 = np.array([1.0 if (0x93 >> k) & 1 else -1.0 for k in range(8)])
        s1 = np.array([1.0 if (0x66 >> k) & 1 else -1.0 for k in range(8)])
        a0 = v0 * s0 + v1 * s1
        a1 = v0 * s0 - v1 * s1
        v0, v1 = a0, a1
        for off in (1, 2, 4):
            p0 = v0[j ^ off]
            p1 = v1[j ^ off]
            neg = (j & off) != 0
            v0 = np.where(neg, p0 - v0, v0 + p0)
            v1 = np.where(neg, p1 - v1, v1 + p1)
        v0 *= 0.25
        v1 *= 0.25
        out = np.zeros(16, dtype=np.float64)
        out[0::2] = v0
        out[1::2] = v1
        cols.append(out)
    return np.stack(cols, axis=1)


def _read_header(path: str | Path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    base = 8 + n
    meta = hdr.pop("__metadata__", {}) or {}
    return meta, hdr, base


def decode_linear(q: np.ndarray, sf: np.ndarray, sg: float, rows: int, cols: int, do_rht: bool = True) -> np.ndarray:
    """Decode one NVFP4-RHT16 linear weight to float32 [rows, cols]."""
    assert q.shape == (rows, cols // 2), (q.shape, rows, cols)
    assert cols % 64 == 0 and rows % 128 == 0
    sf_flat = np.ascontiguousarray(sf).reshape(-1)
    m_tiles = rows // 128
    k_tiles = cols // 64
    assert sf_flat.size == m_tiles * k_tiles * 512, (sf_flat.size, m_tiles, k_tiles)

    # decode q nibbles -> [rows, cols]
    lo = decode_e2m1(q & 0xF)
    hi = decode_e2m1(q >> 4)
    v = np.empty((rows, cols), dtype=np.float32)
    v[:, 0::2] = lo
    v[:, 1::2] = hi
    del lo, hi

    # sf layout inside cell: (((row32*4 + sub)*4) + sub_block) with 512 bytes = 32 rows x 4 sub x 4 sub_block
    # reshape [m, k, 512] -> [m, k, 32(row32), 4(sub), 4(sub_block)]
    sf_cells = sf_flat.reshape(m_tiles, k_tiles, 32, 4, 4)
    # build [rows, cols//16]
    scales = np.empty((rows, cols // 16), dtype=np.float32)
    for r in range(rows):
        m = r // 128
        ri = r % 128
        row32 = ri % 32
        sub = ri // 32
        b = sf_cells[m, :, row32, sub, :]  # [k_tiles, 4] = (k_tile, sub_block)
        scales[r] = decode_e4m3n(b.reshape(-1))
    del sf_cells

    vb = v.reshape(rows, cols // 16, 16)
    vb *= scales[:, :, None]
    del scales
    vb *= np.float32(sg)
    if do_rht:
        M = rht16_matrix().astype(np.float32)  # M[out, in]; encode y = M @ x, decode x = M^T y
        vb = vb @ M
    del v
    return np.ascontiguousarray(vb.reshape(rows, cols), dtype=np.float32)


def encode_linear(x: np.ndarray, do_rht: bool = True):
    """CPU replica of nvfp4_quantize_rht16 (for oracle round-trip tests only)."""
    x = np.asarray(x, dtype=np.float32)
    rows, cols = x.shape
    assert rows % 128 == 0 and cols % 64 == 0
    M = rht16_matrix().astype(np.float32)
    y = x
    if do_rht:
        y = (x.reshape(rows, cols // 16, 16) @ M.T).reshape(rows, cols)
    raw_amax = float(np.max(np.abs(x)))
    s_glob = np.float32(raw_amax * ((3.0 if do_rht else 1.0) / (6.0 * 448.0)))
    if s_glob == 0:
        s_glob = np.float32(1e-12)
    # per 16 block amax
    yb = y.reshape(rows, cols // 16, 16)
    bm = np.max(np.abs(yb), axis=2)  # [rows, blocks]
    sb = np.minimum(bm / (6.0 * float(s_glob)), 448.0).astype(np.float32)
    # e4m3 round-trip: emulate via decode table nearest (build table of all 256 values)
    tbl = decode_e4m3n(np.arange(256, dtype=np.uint8))
    fin = np.isfinite(tbl)
    sb_idx = np.zeros(sb.shape, dtype=np.uint8)
    # nearest e4m3 value
    d = np.abs(sb[..., None] - tbl[None, None, :])
    d[..., ~fin] = np.inf
    sb_idx = np.argmin(d, axis=-1).astype(np.uint8)
    sb_deq = decode_e4m3n(sb_idx)
    eff = np.maximum(sb_deq * float(s_glob), 1e-30)
    qf = yb / eff[..., None]
    # encode E2M1 RNE: choose nearest of LUT values
    mags = E2M1_LUT
    a = np.abs(qf)
    # nearest even rounding among LUT (approx nearest; good enough for oracle)
    idx = np.argmin(np.abs(a[..., None] - mags[None, None, None, :]), axis=-1).astype(np.uint8)
    sign = (qf < 0).astype(np.uint8) << 3
    nib = (sign | idx).astype(np.uint8).reshape(rows, cols)
    q = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
    # sf bytes
    sf = np.zeros((rows // 128, cols // 64, 32, 4, 4), dtype=np.uint8)
    for r in range(rows):
        m = r // 128; ri = r % 128; row32 = ri % 32; sub = ri // 32
        for kb in range(cols // 16):
            k_tile = kb // 4; sbk = kb % 4
            sf[m, k_tile, row32, sub, sbk] = sb_idx[r, kb]
    return q, sf.reshape(rows // 128, cols // 64, 512), np.array([s_glob], dtype=np.float32)


class TensorStore:
    """Random-access reader for a safetensors file (header parsed lazily, tensors read on demand)."""

    DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16, "U8": np.uint8, "I8": np.int8,
              "I32": np.int32, "I64": np.int64, "U32": np.uint32, "U16": np.uint16}

    def __init__(self, path: str | Path):
        self.path = str(path)
        self.meta, self.header, self.base = _read_header(self.path)
        self._fh = open(self.path, "rb")

    def close(self):
        self._fh.close()

    def keys(self, prefix: str = ""):
        return [k for k in self.header if k.startswith(prefix)]

    def raw(self, name: str) -> np.ndarray:
        info = self.header[name]
        s, e = info["data_offsets"]
        self._fh.seek(self.base + s)
        dt = self.DTYPES[info["dtype"]]
        return np.frombuffer(self._fh.read(e - s), dtype=dt).reshape(info["shape"])

    def f32(self, name: str) -> np.ndarray:
        a = self.raw(name)
        if self.header[name]["dtype"] == "BF16":
            return (a.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        return a.astype(np.float32)

    def decode_linear(self, prefix: str, do_rht: bool | None = None) -> np.ndarray:
        q = self.raw(prefix + ".q")
        sf = self.raw(prefix + ".sf")
        sg = float(self.f32(prefix + ".sg")[0])
        rows = q.shape[0]
        cols = q.shape[1] * 2
        if do_rht is None:
            do_rht = self.meta.get("do_rht", "true") == "true"
        return decode_linear(q, sf, sg, rows, cols, do_rht)


def _cli():
    import argparse
    import time
    ap = argparse.ArgumentParser(description="Inspect/decode RH-H3-Infinite NVFP4-RHT16 checkpoint")
    ap.add_argument("ckpt", nargs="?", default=r"D:/AI/convert/RH-H3-Infinite/models/rh_h3_infinite_exp4c_g080_nvfp4.safetensors")
    ap.add_argument("--decode", default="", help="e.g. blocks.0.wqkv -> print stats of decoded f32 weight")
    args = ap.parse_args()
    st = TensorStore(args.ckpt)
    print("metadata:", {k: (v[:80] + "..." if len(v) > 80 else v) for k, v in st.meta.items()})
    if args.decode:
        t0 = time.time()
        w = st.decode_linear(args.decode)
        dt = time.time() - t0
        finite = np.isfinite(w)
        print(f"{args.decode}: decoded {w.shape} in {dt:.1f}s finite={finite.mean():.6f}")
        print("  absmax", float(np.abs(w).max()), "rms", float(np.sqrt((w ** 2).mean())),
              "mean", float(w.mean()), "min", float(w.min()), "max", float(w.max()))
        rms_row = np.sqrt((w ** 2).mean(axis=1))
        print("  row rms min/median/max", float(rms_row.min()), float(np.median(rms_row)), float(rms_row.max()))
        print("  frac |w|<1e-6", float((np.abs(w) < 1e-6).mean()))
    st.close()


if __name__ == "__main__":
    _cli()
